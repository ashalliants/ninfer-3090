#include "serve/serve_options.h"
#include "ninfer/kv_format.h"

#include "serve/http_security.h"
#include "serve/serve_config_file.h"
#include "serve/serving_profile.h"

#include <algorithm>
#include "models/qwen3_5/lossy_options.h"
#include "product/reasoning_loop_options.h"
#include "product/speculative_options.h"
#include "ninfer/card_profile.h"
#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

// Whether an optional flag value follows: a number ("0.3", ".5", "1", "-1"), never another flag.
bool looks_like_number(const char* text) {
    const std::string_view v(text);
    const std::size_t digit = !v.empty() && (v.front() == '-' || v.front() == '+') ? 1 : 0;
    return v.size() > digit &&
           (std::isdigit(static_cast<unsigned char>(v[digit])) != 0 || v[digit] == '.');
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

// The tripwire limit may be "inf": then only NaN and infinite values are reported.
float parse_tripwire_limit(const char* text) {
    if (std::string_view(text) == "inf") { return std::numeric_limits<float>::infinity(); }
    return parse_float_in(text, "numeric-tripwire-limit", std::numeric_limits<float>::min(),
                          std::numeric_limits<float>::max());
}

// --prefill-cpu-share F: a decimal in [0, 1] with at most two digits after the point ("0.6", "0.55",
// "1", ".5"), kept exactly as the reduced fraction F * 100 / 100 (0.6 is 3 / 5). More digits are
// refused rather than rounded, so the share the CPU takes is the one asked for.
ninfer::FlashNextOptions::Fraction parse_share(const char* text) {
    const std::string_view v(text);
    const auto refuse = [&] {
        return std::invalid_argument("--prefill-cpu-share takes a value in [0, 1] with at most two decimal places "
                                     "(for example 0.6): " +
                                     std::string(v));
    };
    const std::size_t point = v.find('.');
    const std::string_view whole = v.substr(0, point);
    const std::string_view part  = point == std::string_view::npos ? std::string_view() : v.substr(point + 1);
    const auto digits = [](std::string_view d) {
        return std::all_of(d.begin(), d.end(), [](char c) { return c >= '0' && c <= '9'; });
    };
    if ((whole.empty() && part.empty()) || whole.size() > 3 || part.size() > 2 || !digits(whole) || !digits(part)) {
        throw refuse();
    }
    std::uint32_t hundredths = 0;
    for (const char c : whole) { hundredths = hundredths * 10 + static_cast<std::uint32_t>(c - '0'); }
    hundredths *= 100;
    for (std::size_t i = 0; i < 2; ++i) {
        hundredths += (i < part.size() ? static_cast<std::uint32_t>(part[i] - '0') : 0U) * (i == 0 ? 10U : 1U);
    }
    if (hundredths > 100) { throw refuse(); }
    std::uint32_t a = hundredths, b = 100; // a becomes gcd(hundredths, 100)
    while (b != 0) {
        const std::uint32_t r = a % b;
        a                     = b;
        b                     = r;
    }
    return {hundredths / a, 100 / a}; // 0 reduces to 0 / 1
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

// A whole-MiB option as bytes. The planners add these to other byte counts, convert them to signed
// 64-bit and divide them into 32-bit frame counts, so the value is bounded to 1 TiB (far above any
// real headroom or cache size) rather than to the 64-bit byte range.
constexpr std::uint64_t kMaxMibOption = 1ULL << 20;

std::uint64_t parse_mib_bytes(const char* text, const char* label) {
    const std::uint64_t mib = parse_u64(text, label);
    if (mib > kMaxMibOption) {
        throw std::invalid_argument(std::string("--") + label + " is out of range");
    }
    return mib << 20U;
}

std::size_t parse_host_context_mib(const char* text) {
    constexpr std::size_t bytes_per_mib = 1ULL << 20;
    constexpr std::size_t maximum       = std::numeric_limits<std::size_t>::max();
    const std::string_view value(text);
    const std::size_t point      = value.find('.');
    const std::string_view whole = value.substr(0, point);
    std::string_view fraction =
        point == std::string_view::npos ? std::string_view{} : value.substr(point + 1);
    if (whole.empty() || whole.find_first_not_of("0123456789") != std::string_view::npos ||
        (point != std::string_view::npos &&
         (fraction.empty() ||
          fraction.find_first_not_of("0123456789") != std::string_view::npos))) {
        throw std::invalid_argument("--host-context-mib requires a nonnegative decimal MiB value");
    }

    std::size_t whole_mib = 0;
    for (const char character : whole) {
        const std::size_t digit = static_cast<std::size_t>(character - '0');
        if (whole_mib > (maximum / bytes_per_mib - digit) / 10) {
            throw std::invalid_argument("--host-context-mib is out of range");
        }
        whole_mib = whole_mib * 10 + digit;
    }

    // A whole-byte MiB value has at most 20 fractional decimal digits (1 MiB = 2^20 bytes).
    // Use exact integer arithmetic so decimal parsing cannot round the requested budget upward:
    // F / 10^k MiB is F * 2^(20-k) / 5^k bytes, a whole number exactly when 5^k divides F. Long
    // division of the digit string by 5^k keeps every intermediate below 10 * 5^20 (portable to
    // MSVC, which has no 128-bit integer), and the quotient F / 5^k is below 2^k <= 2^20.
    while (!fraction.empty() && fraction.back() == '0') { fraction.remove_suffix(1); }
    if (fraction.size() > 20) {
        throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
    }
    std::uint64_t divisor = 1;
    for (std::size_t digit = 0; digit < fraction.size(); ++digit) { divisor *= 5; }
    std::uint64_t quotient  = 0;
    std::uint64_t remainder = 0;
    for (const char character : fraction) {
        const std::uint64_t partial = remainder * 10 + static_cast<std::uint64_t>(character - '0');
        quotient                    = quotient * 10 + partial / divisor;
        remainder                   = partial % divisor;
    }
    if (remainder != 0) {
        throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
    }
    const std::size_t fractional_bytes =
        static_cast<std::size_t>(quotient << (20U - static_cast<unsigned>(fraction.size())));
    const std::size_t whole_bytes      = whole_mib * bytes_per_mib;
    if (fractional_bytes > maximum - whole_bytes) {
        throw std::invalid_argument("--host-context-mib is out of range");
    }
    return whole_bytes + fractional_bytes;
}

DenseQ8 parse_dense_q8(std::string_view value) {
    if (value == "head") { return DenseQ8::Head; }
    if (value == "all") { return DenseQ8::All; }
    throw std::invalid_argument("invalid --dense-q8 (head or all): " + std::string(value));
}

ExpertsMxfp8 parse_experts_mxfp8(std::string_view value) {
    if (value == "auto") { return ExpertsMxfp8::Auto; }
    if (value == "on") { return ExpertsMxfp8::On; }
    if (value == "off") { return ExpertsMxfp8::Off; }
    throw std::invalid_argument("invalid --mxfp8-experts (auto, on or off): " + std::string(value));
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

} // namespace

std::vector<std::string> graft_selection_names(const std::string& selection) {
    std::vector<std::string> names;
    if (selection.empty()) { return names; }
    std::size_t begin = 0;
    while (true) {
        const std::size_t plus = selection.find('+', begin);
        names.push_back(selection.substr(begin, plus == std::string::npos ? std::string::npos : plus - begin));
        if (plus == std::string::npos) { return names; }
        begin = plus + 1;
    }
}

void validate_route_defaults(const ServeOptions& options, const std::string& architecture) {
    if (architecture == "inkling2" && graft_selection_names(options.default_graft).size() > 1) {
        throw std::invalid_argument("--default-graft '" + options.default_graft +
                                    "': Inkling-2 applies one graft per request, not a '+' combination");
    }
}

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " (--models-dir DIR | --models-preset FILE) [--models-max N] [--no-models-autoload] "
           "[options passed to every model]    (router mode: several models, no artifact path)\n"
           "   or: " +
           argv0 +
           " <model.ninfer> [--profile auto|tuned|none] [--print-settings] [--config FILE] [--prefer OPTION[=VALUE]]... [--host H] [--port N] [--api-key KEY] [--admin-key KEY] "
           "[--allowed-host NAME]... "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--fit-context MIN] "
           "[--max-concurrency N] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--prefill-chunk N] [--prefill-stall-budget-ms N] [--yield-long-prefill-ms N] "
           "[--prefill-decode-share P] [--prefill-layer-slices N] [--prefill-batch-tokens N] "
           "[--prefill-order rotate|shortest] "
           "[--lossy-prefill-min-tokens N] [--lossy-prefill-strategy select|summary] "
           "[--log-stats-interval-ms N] "
           "[--device N] "
           "[--context-cost-presets FILE] "
           "[--max-request-mib N] [--media-cache-mib N] [--media-live-mib N] "
           "[--media-preprocess-threads N] "
           "[--device-state-slots N] [--host-context-mib N | --auto-host-cache "
           "[--host-cache-reserve-mib N] [--host-cache-max-mib N] [--host-cache-percent N]] "
           "[--host-pause-reserve-mib N] "
           "[--request-log-jsonl FILE] [--request-log-lossy-detail] "
           "[--history FILE [--history-max-mib N]] "
           "[--context-store DIR [--context-store-max-gib N] [--context-store-ttl-hours N] "
           "[--context-store-idle-seconds N] [--context-store-quiet-seconds N] "
           "[--context-store-buffer-mib N] [--context-store-memory-mib N] "
           "[--context-store-restore-seconds N] "
           "[--context-store-flush-seconds N] [--context-store-compress] "
           "[--context-store-peer DIR]... [--context-store-peer-poll-ms N] "
           "[--context-store-s3-endpoint URL --context-store-s3-bucket NAME "
           "[--context-store-s3-prefix P] [--context-store-s3-region R] "
           "[--context-store-s3-upload-delay-seconds N]]] "
           "[--no-exit-on-engine-failure] "
           "[--response-store-max-records N] [--response-store-max-mib N] [--reply-replay-mib N] "
           "[--kv-dtype " + kv_format_names() + "|<per-layer INT8-family runs, e.g. rk4v4x12,int8x4>|fp16|fp32 (Inkling-2: fp16|fp32, or lossy opt-in global rings int8|rk8v4|rk4v4)] [--kv-value-means auto|off|FILE] [--speed exact|fast (Inkling-2; fast is lossy)] [--dense-q8 head|all (lossy)] [--mxfp8-experts auto|on|off] [--no-split-attention] [--prefill-math tc|fp32] "
           "[--spec none | --spec mtp|dflash|dflash2 --draft-tokens N | --spec dspark [--draft-tokens N] [--dspark-window N] [--draft-min-p P] [--dspark-adaptive on|off] | --spec dflash2 --draft-model DIR (Inkling-2)] [--draft-tree auto|on|off] "
           "[--ngram-draft-tokens 0|2..7|15] [--ngram-min-match N] [--adaptive-draft-tokens 0|N] [--mtp-batch-drafts auto|off|N,N,...] "
           "[--relaxed-drafting [P]] [--draft-context-rows N] "
           "[--default-max-tokens N] [--max-output-tokens N] [--default-thinking-budget N] "
           "[--reasoning-loop off|stop|conclude] "
           "[--vision] [--vision-residency resident|overlay] [--vision-max-merged N] "
           "[--no-cuda-graph] [--no-prefix-reuse] [--devices N,M,...] [--stage-layers A,B,...] "
           "[--ngram-volume FILE] [--ngram-keepalive-ms N] [--ngram-ram-mib N|auto] [--expert-state FILE|--no-expert-state] [--default-expert-state FILE] "
           "[--vram-headroom-mib N] [--shared-expert-stream] [--mtp-constrained|--no-mtp-constrained] [--mtp-joint-acceptance] [--mtp-staged-drafts] [--mtp-draft-vocab PATH|auto|tokenizer|off] [--mtp-rows-verify] [--ngram-prefetch] "
           "[--hot-embedding-rows N] [--gdn-head-map] [--moe-precast-input [--moe-gate-up-registers]] "
           "[--moe-fused-route] [--cpu-verify-misses] [--prefill-cpu-share F [--prefill-cpu-all-columns N] [--prefill-cpu-max-columns N]] [--cpu-verify-workers N] [--gdn-async-commit] [--hc-int8 [--hc-fused-read] | --no-hc-int8] "
           "[--ngram-flag-wait] [--partial-ram-residency] [--ggml-decode-mma] "
           "[--ram-headroom-mib N] [--allow-unlocked-host-memory] [--expert-cache-mib N] [--engram-dir DIR] [--context-nvme-mib N [--context-nvme-dir DIR]] [--no-resident-resume] "
           "[--chat-template FILE] "
           "[--lm-head-draft] [--lm-head-q4|--lm-head-q6] [--embedding-q4|--embedding-q6] [--mtp-experts-q4] "
           "[--gdn-state-fp16] [--numeric-tripwire [--numeric-tripwire-limit F|inf]] "
           "[--progress-anchor-tokens N [--progress-anchors-shared]] [--admission-fit-check] "
           "[--admission-affinity] "
           "[--model-suspend [--suspend-snapshot pageable|pinned] "
           "[--suspend-weights artifact|host] [--no-auto-resume] [--sleep-idle-seconds N]] "
           "[--models-dir DIR] [--models-preset FILE] [--models-max N] [--no-models-autoload] "
           "[--unload-idle-seconds N] "
           "[--mlp-a8-decode] [--verify-a8 | --no-verify-a8] [--no-prefill-a8] "
           "[--prefill-cublas | --no-prefill-cublas] [--no-prefill-cublas-projections] "
           "[--no-thinking] [--preserve-thinking] [--tolerant-tool-calls] "
           "[--graft NAME=PATH]... [--default-graft NAME] [--lora NAME=PATH]... [--default-lora NAME] "
           "[--reasoning-effort minimal|low|medium|high|xhigh|max] [--cors] [--open-chat] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy]\n"
           "       [--log-level trace|debug|info|warning|error|critical|off]\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       --profile tuned serves the model with the settings measured for it on this card (lanes, "
           "context, KV format, speculation, vision, host cache, sampling); every option given wins over them, "
           "and --no-<option> drops one (--no-vision). auto, the default, does so unless an option given shapes "
           "the engine; none never does. --print-settings prints the settings in force as a --config file, "
           "without loading the model\n"
           "       --prefer OPTION[=VALUE] sets --spec, --draft-tokens, --model-suspend or --sleep-idle-seconds "
           "where the model can use it (--prefer spec=mtp --prefer model-suspend) and leaves it out, with a line in "
           "the log, where it cannot: for settings shared by several models. The option given outright wins\n"
           "       --config FILE reads options from a JSON object of flag names without dashes "
           "(\"max-context\": 65536, \"vision\": true; an array repeats a repeatable flag); the "
           "command line wins over the file, except that a repeatable flag (--graft, --lora, "
           "--allowed-host, --context-store-peer, --prefer) keeps the file's entries and adds the command line's. Not "
           "--api-key or --admin-key\n"
           "       --admin-key is a second key for the endpoints that load, unload, sleep, suspend "
           "or resume a model or flush the context store; with it set, --api-key no longer opens "
           "them. It works everywhere --api-key does\n"
           "       --default-max-tokens fixes the output budget of requests that omit a limit; "
           "unset, such a request may run to the end of its context\n"
           "       --max-output-tokens caps the output budget of every request, including ones "
           "that state a larger limit\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --media-cache-mib defaults to 1024; 0 disables retained media reuse\n"
           "       --media-live-mib defaults to 2048 and bounds all live BF16 patch payloads; one "
           "request's images must fit it together (12 MiB per 1,000 image tokens)\n"
           "       --media-preprocess-threads defaults to 0 (auto, at most 16 workers)\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --request-log-lossy-detail adds lossy_prefill.kept_runs (the kept offsets of the "
           "filtered part) to request_done records, for the lossy sweep's kept-block overlap\n"
           "       --history FILE keeps the server's history across restarts for the dashboard's History "
           "page: tokens, speed and GPU figures over time and one line per request, never any prompt "
           "or reply text\n"
           "       --history-max-mib caps that file (default " +
           std::to_string(kDefaultHistoryMaxBytes >> 20) + ", at least " +
           std::to_string(kMinimumHistoryMaxBytes >> 20) +
           "); the oldest requests are dropped to stay under it\n"
           "       --reply-replay-mib (default " +
           std::to_string(kDefaultReplyReplayBytes >> 20) +
           ") bounds the finished replies kept in memory for 10 minutes, so a client that sent an "
           "Idempotency-Key and lost its connection can collect its reply; 0 turns this off\n"
           "       --model-id overrides the artifact metadata.name reported by the server\n"
           "       --allowed-host NAME is one more name the Host check of a server without "
           "--api-key accepts, besides localhost, IP addresses and the --host name (with --host "
           "0.0.0.0: the machine's names and host.docker.internal). Repeatable\n"
           "       without --api-key or --cors, a browser request from another web origin is "
           "refused\n"
           "       --open-chat opens the chat page in your browser once the model is ready. It does nothing "
           "unless you started the server from a terminal on a machine with a screen\n"
           "       Responses state is process-local and bounded to 1024 records / 256 MiB by "
           "default\n"
           "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
           "       --vision enables media and loads the fixed Vision GPU allocations\n"
           "       --vision-residency overlay keeps the Vision tower in host memory and borrows "
           "device memory per image\n"
           "       --vision-max-merged bounds the merged tokens of one media item (default 16384); "
           "larger media is downscaled\n"
           "       --kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom\n"
           "       --fit-context MIN makes --max-context a ceiling: when it does not fit the GPU "
           "memory free after the weights, less " +
           std::to_string(kFitContextHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB (--vram-headroom-mib N changes it) kept spare, the server starts at the largest multiple of " +
           std::to_string(kFitContextStepTokens) +
           " tokens that does (the KV pool follows) and logs the reduction; below MIN it refuses "
           "to start\n"
           "       --prefill-stall-budget-ms N cuts a prefill step so the cost model predicts it to take "
           "at most N ms whenever another lane is decoding (steps are multiples of 128 tokens, never "
           "below 512). A step normally runs the whole --prefill-chunk, which pauses every other "
           "stream for its duration. Smaller steps make the prompt itself slower; 0 (the default) "
           "keeps the planned chunk\n"
           "       --yield-long-prefill-ms N lets the request at the head of the queue pause a prefill "
           "that still has at least N ms of work left, when its own prefill costs at most a "
           "quarter of that, instead of waiting out the whole prompt. The paused prefill keeps its "
           "progress as a snapshot and resumes behind the newcomer (at most four pauses per "
           "request; prompts with media are never paused). Off by default\n"
           "       --prefill-decode-share P runs decode rounds for P percent of the time a prefill step "
           "took before the next step starts, while another lane is decoding (0-90). Streams get a "
           "burst of tokens after every step instead of one and the prompt takes longer while it "
           "lasts; the longest gap is still a step, so combine it with --prefill-stall-budget-ms. "
           "Off by default\n"
           "       --prefill-layer-slices N runs each text prefill chunk as N slices of layers while "
           "another lane is decoding, and lets that lane's decode round run between slices: its "
           "gap shrinks to a slice while the chunk keeps its size (so the prompt is not slowed "
           "the way a smaller --prefill-chunk or a stall budget slows it). Shorter steps run in "
           "proportionally fewer slices. Not for media, DFlash "
           "or a pipeline split; 0 or 1 is off, at most 16. Off by default\n"
           "       --prefill-batch-tokens N (Qwen3.5/3.6) runs the prefill steps of several waiting "
           "prompts as one step of at most N tokens (and one --prefill-chunk): attention per "
           "prompt, the FFN once over all of them, so a burst of short prompts on the MoE model "
           "prefills faster. A prompt joins with its whole remaining text only (no media, lossy "
           "prefill, logprobs, grammar, LoRA, control vector or DFlash); results match solo "
           "prefill to rounding, not bit for bit. Beside a decoding lane with --prefill-layer-slices "
           "a batch holds at most the chunk divided by the slices. Not with a stall budget or a "
           "decode share. Off (0) by default\n"
           "       --prefill-order rotate|shortest picks which resident prefill runs next. rotate "
           "(the default) takes turns, so two long prompts both finish late; shortest runs the "
           "earliest deadline first, a request's deadline being when it arrived plus its own "
           "prefill time: short prompts overtake long ones, and waiting ages a long one so it is "
           "never passed over for good\n"
           "       --lossy-prefill-min-tokens N filters a prompt whose part after the product prompt "
           "(leading system/developer messages and tools) has more than N tokens: a scout pass "
           "scores blocks and only the kept ones are "
           "prefilled (lossy: the dropped text is not seen by the model). Text-only Qwen3.5 dense, "
           "not for private conversation reuse. 0 (the default) is off. Tuning: "
           "--lossy-prefill-keep F (share of blocks kept, (0,1], default 0.3), "
           "--lossy-prefill-filter-layer N (full-attention layer, default 7), "
           "--lossy-prefill-block N (tokens, multiple of 16, default 64), "
           "--lossy-prefill-recent N (always-kept tail tokens, default 4096), "
           "--lossy-prefill-head N (always-kept head tokens, default 256), "
           "--lossy-prefill-query-rows N (1-256, default 64), "
           "--lossy-prefill-pool-window N (per-token max-pooling width, odd, default 33), "
           "--lossy-prefill-skip F (keep everything when the kept share would exceed F, (0,1], at least "
           "the keep share, default 0.8), "
           "--lossy-prefill-scout-a4 (int4 scout GEMMs)\n"
           "       --lossy-prefill-strategy select|summary picks how such a prompt is shortened: "
           "select (the default) is the scout and block selection above; summary replaces the "
           "middle of the conversation with one deterministic summary message (no model call) and "
           "prefills that as an ordinary prompt, ignoring the selection knobs. Opt-in, for "
           "comparison. --lossy-prefill-summary-max-tokens N bounds the summary at "
           "min(0.06 x max_context, N) tokens, at least 1500 (default 8000)\n"
           "       --prefill-cublas hands wide prefill GEMMs to cuBLAS: a large prefill speedup for a "
           "small perplexity cost (docs/performance.md), off by default, and it wants a larger "
           "--prefill-chunk to pay; in sm_70 (Tesla V100) builds it is FP16, exact in its scales, "
           "and on by default, and --no-prefill-cublas turns it off; "
           "--no-prefill-cublas-projections keeps the attention and GDN input projections off that "
           "route\n"
           "       Qwen3.8-Flash-Next (one to eight requests at once, --kv-dtype int8|rk8v4|rk4v4; \"the same "
           "output\" below is what an option is designed to keep, not yet checked on a GPU): prefix "
           "reuse keeps "
           "checkpoints in pinned RAM (--host-context-mib, default 4096, 0 turns reuse off) or, with "
           "--context-nvme-mib N, in a scratch file of up to N MiB on local disk (removed at exit; "
           "--context-nvme-dir DIR, default beside the model) with --host-context-mib as its RAM "
           "cache (0: disk only); --context-store DIR keeps it across restarts; with one lane a "
           "finished request's state stays on the GPU and the conversation's next turn resumes from it "
           "without copying its checkpoint back (--no-resident-resume always restores from the cache; "
           "the same output); "
           "DeepSeek-V4.1-Flash reads its Engram tables from --engram-dir DIR (or NINFER_DSV4_ENGRAM_DIR), the folder "
           "python3 -m tools.convert.dsv4_engram_volume writes; without one layers 1 and 14 run without their injection "
           "and the answers are of reduced quality; "
           "--ngram-volume FILE is its n-gram table (default <model>.ngram); --ngram-keepalive-ms N "
           "reads a block from it after N ms of idleness so the drive stays awake (default 40, "
           "0 turns it off, at most 60000); --ngram-ram-mib N|auto holds up to N MiB of the n-gram table in RAM "
           "(auto: all the RAM ledger spares after the experts, the context cache, the other planned "
           "allocations, the reserve and 2 GiB more), loaded in the background, so a prompt reads that "
           "share of its rows from RAM instead of the drive (default 0, off; the same output). With "
           "--partial-ram-residency what was asked for beyond that is kept in the expert RAM slots no expert "
           "uses yet, at no cost in RAM (on by default in Tesla V100 builds, NINFER_NGRAM_BORROW=0/1 overrides): each slot goes back to its expert the moment a long context or a "
           "wide prefill needs it, and its rows are read from the drive again; --expert-state FILE "
           "keeps the VRAM expert cache's state across restarts (default <model>.expert-state; "
           "--no-expert-state starts it empty and saves nothing); --default-expert-state FILE is a state "
           "shipped for a fresh install, read only when the saved one does not load (missing, another "
           "copy, damaged; default <model>.expert-state.default); --vram-headroom-mib N is the VRAM "
           "the expert cache leaves free for the desktop (default 512 with a display, 256 without); "
           "--ram-headroom-mib N is the RAM left free for the system once every expert is pinned "
           "(default 2048; startup refuses when it cannot be kept); --allow-unlocked-host-memory "
           "(Linux) skips the preflight refusal when RLIMIT_MEMLOCK is below the pinned total, the "
           "same way the Windows WDDM page-lock cap is already only a warning: the real cudaHostAlloc "
           "calls decide, and a pin that genuinely cannot be made still fails loudly where it is made "
           "(off by default; some containers cap RLIMIT_MEMLOCK with no way to raise it, even as root); "
           "--expert-cache-mib N caps the "
           "expert cache (for measurement); --shared-expert-stream runs each MoE block's shared "
           "expert on a second CUDA stream beside the routed experts (high priority in eager calls "
           "only; CUDA graphs ignore stream priority; the same output, bit for bit; off by default); with --spec mtp, "
           "constrained requests (JSON schema, grammar, and any request that offers tools) speculate "
           "too, accepting each draft under its own grammar mask; --no-mtp-constrained decodes them "
           "without MTP (--mtp-constrained, the default, needs --spec mtp); --mtp-joint-acceptance "
           "(--spec mtp) drafts --draft-tokens each round and verifies the drafts whose joint chance "
           "of acceptance, estimated from each draft's probability, stays above an adaptive threshold "
           "(off by default: an acceptance estimate picks the count before drafting); --mtp-staged-drafts "
           "(needs --mtp-joint-acceptance) drafts one step at a time and stops once no further draft "
           "could be verified (the same output; off by default: every round drafts --draft-tokens); "
           "--mtp-draft-vocab PATH|auto|tokenizer|off (--spec mtp) makes the drafter score only a list of token "
           "ids, so a draft step reads a smaller head (the same output): the int32 ids in PATH, or with "
           "tokenizer the list derived from the model's tokenizer (every id below 65,536, the CJK-text ids "
           "below 120,000 and the added tokens); auto, the default, is tokenizer on a Tesla V100 and the full "
           "head elsewhere; off: the full head); "
           "--mtp-rows-verify "
           "(needs --mtp-joint-acceptance) batches a genuine draft-and-verify across every eligible row "
           "when two or more lanes decode together, instead of always falling back to a plain round "
           "(off by default: a known bug currently leaves one row's acceptance near zero once two rows "
           "speculate together, see docs/maintainer/mtp-multi-row-lanes-design.md); --ngram-prefetch "
           "(--spec mtp) reads the anchor column's n-gram rows while the drafter runs, so verification "
           "finds them cached (off by default); --hot-embedding-rows N keeps only the token embedding's "
           "first N rows in VRAM and reads the rest from pinned RAM, freeing VRAM for the expert cache "
           "(Flash-Next) or the KV cache (Qwen3.8-27B, Q4 embedding; 8192 frees about 600 MiB) "
           "(the same output; 0, the default, keeps the whole table in VRAM; at most the vocabulary); "
           "--gdn-head-map reads the GDN's key heads through the tiled head map instead of copying "
           "them per value head (the same output, bit for bit; off by default); --moe-precast-input "
           "casts each routed-expert call's input to A8 once instead of in every gate/up block (the same "
           "output, bit for bit; on by default with Qwen4-35B-A3B and Qwen3.8-Flash-Next, which use it for "
           "the next option); --moe-gate-up-registers computes the routed experts' "
           "gate/up rows from registers in a grid that stays resident (the same output, bit for bit; on "
           "by default with Qwen4-35B-A3B and Qwen3.8-Flash-Next; needs --moe-precast-input); --moe-fused-route routes and dispatches the routed "
           "experts of a decode call in one launch instead of two (the same output, bit for bit; off by "
           "default); --cpu-verify-misses (--spec mtp) computes some of each verification round's "
           "uncached experts on N CPU threads (--cpu-verify-workers, default 6) beside the GPU instead "
           "of reading them over PCIe (the same output, bit for bit; off by default); --prefill-cpu-share F "
           "computes the share F (0..1, two decimals; Basalt uses 0.6) of each layer's uncached experts of "
           "a prefill call on the same CPU threads, the ones routed fewest tokens first, while the GPU "
           "copies the rest (a call that streams its experts leaves out the least-used ones for it; the "
           "same output, bit for bit; 0, the default, is off); --prefill-cpu-all-columns N (with "
           "--prefill-cpu-share) gives the CPU every uncached expert it can take (share 1) in prefill calls "
           "of at most N tokens, whose uncached experts see few tokens each: faster than copying them over "
           "a slow PCIe link (scripts/run-v100.sh sets 1024; the same output, bit for bit; 0, the default, "
           "is off); --prefill-cpu-max-columns N (with --prefill-cpu-share, 1..64; 1..256 in Tesla V100 builds) lets the CPU take uncached "
           "experts routed up to N tokens, a wider one as several jobs of 8, so a cold expert routed many "
           "tokens is computed beside the GPU instead of copied over PCIe inside its layer (scripts/run-v100.sh "
           "sets 64; the same output, bit for bit; 8, the default, is the CPU job width); --gdn-async-commit "
           "(--spec mtp) folds each verification's accepted columns into the GDN state on a side stream "
           "while the drafter catches up and drafts the next round (the same state, bit for bit; off by "
           "default); --hc-int8 makes int8 copies of the hyper-connection mixers' weights at startup and "
           "reads those (fewer bytes per token; changes the numerics; about 0.68 GB more VRAM on "
           "Qwen3.8-Flash-Next, 0.38 GB on Qwen4-35B-A3B; off by default, except that Qwen4-35B-A3B on sm_80 and newer "
           "cards makes them when the expert cache still holds 95% of its experts beside them); "
           "--hc-fused-read (with --hc-int8) reads each decode MoE block's input in one fused "
           "read: the previous inject, the int8 mixer, the router with its routing and dispatch, and the "
           "experts' A8 input (fewer launches; the same output as --hc-int8 alone, bit for bit; off by "
           "default, on with Qwen4-35B-A3B's default int8 mixers); --no-hc-int8 keeps the BF16 mixers "
           "where --hc-int8 and --hc-fused-read are on by default; --ngram-flag-wait runs a decode round (and an MTP verification) as one CUDA graph that "
           "waits on the GPU for the host to read the round's n-gram rows, instead of two graphs around the "
           "read (the same output, bit for bit; off by default); --partial-ram-residency keeps only the "
           "experts the VRAM cache does not hold in RAM (the hottest are read straight into VRAM), so packs "
           "larger than RAM load; the same output, bit for bit; the cache keeps its startup size and long "
           "prompts prefill without the expert stream (off by default); --ggml-decode-mma runs the dense "
           "GGML layers of decode steps, MTP drafts and verification on the int8 tensor cores (16 rows by 8 "
           "columns per instruction) instead of the dp4a GEMV (the same A8 cast and integer products, summed "
           "in another fixed order: changes the numerics slightly; prefill unchanged; off by default); "
           "--vision takes "
           "images when "
           "the model was converted with "
           "--mmproj (its vision tower stays in host memory and borrows expert-cache memory per image)\n"
           "       --ngram-draft-tokens 2..7 enables standalone MiniCPM5 lookup on a Tesla V100 (one lane, K8I4, context <=8192). 15 adds n-gram copy drafting beside --spec dflash2 or --spec mtp (mixed speculation, one lane): when the "
           "text being written already appeared in the request (a tool result, the prompt or the "
           "output so far), a round verifies up to 15 copied tokens instead of the draft model's "
           "proposal; verification licenses every token, so a wrong copy costs speed, never "
           "output. 0 (the default) disables it. "
           "--ngram-min-match N (4..64, default 12) is how many tokens must match before a copy "
           "is proposed\n"
           "       --adaptive-draft-tokens N (with --spec dflash2 and --draft-tokens above N; 3 suits "
           "the Qwen3.5 models, 7 beside 15 Muse Glimmer) captures "
           "a second, narrower draft window and runs it on rounds where recent acceptance is low, "
           "where the wide window wastes time on rejected drafts. It costs one more set of CUDA "
           "Graphs (startup refuses when they do not fit); output is still verified by the "
           "target. 0 (the default) disables it\n"
           "       --draft-tree auto|on|off: Muse Glimmer and Qwen3.8-27B with --spec dflash2 verify the best "
           "tree of the drafter's candidates instead of one chain, at the "
           "same verify width, so more drafts survive each round. auto (the default) uses it "
           "where it is supported (one device; Muse Glimmer: the bf16 or k8i4 KV cache; Qwen3.8-27B: "
           "rk4v4 with 3 to 7 draft tokens, not on a V100); on refuses to start elsewhere; "
           "off keeps the chain\n"
           "       --spec none loads no drafter. Leaving --spec out does the same, except for NemoChonk with\n"
           "       --max-concurrency 1, which then drafts up to 2 tokens a round with its MTP layer where the\n"
           "       experts still fit in RAM beside it; the output is the same either way\n"
           "       --mtp-batch-drafts auto|off|N,N,... With --spec mtp, how many drafts a round makes when several requests decode together: entry i is for i + 1 requests, the last repeats, and 0 decodes without drafting while keeping the MTP head current. Drafting pays when one request decodes, but a batch of several verifies every draft of every request, and on the 35B-A3B their experts then cover most of the bank. auto (the default) uses the measured table where there is one (Qwen3.6-35B-A3B on a Tesla V100), else --draft-tokens at every width; off always uses --draft-tokens. Output is the same either way\n"
           "       --speed exact|fast (Inkling-2; exact by default). fast trades a little accuracy for speed "
           "(CHANGES THE OUTPUT): it drafts with DSpark up to 7 tokens a round, lets a greedy round keep a draft "
           "the model gives at least a tenth of its top token's probability, verifies prompt lookup copies "
           "that extend the drafts, and reads an 8-bit copy of the output head (--dense-q8 head). "
           "Explicit --draft-tokens and --dense-q8 still apply\n"
           "       --relaxed-drafting [P] (off by default; CHANGES THE OUTPUT DISTRIBUTION) keeps a "
           "sampled draft whenever the model gives it probability P or more (0..1, 0.5 without a "
           "value), even where exact speculative sampling would have drawn another token: faster, "
           "but no longer the model's exact distribution. Greedy and constrained requests, tool "
           "calls and control tokens stay exact; a request sets its own P with relaxed_drafting "
           "(false: exact). P 0 makes it per-request only. Needs --spec\n"
           "       --draft-context-rows N (0..2048, off by default) lets the drafter propose up to N "
           "token ids the requests' own prompts and outputs hold (names, identifiers) that the "
           "reduced draft head lacks, scored from the full output head; drafts only, so output is "
           "unchanged. Needs --spec (not Qwen3.8-Flash-Next, which drafts with its full head)\n"
           "       --no-prefix-reuse disables cross-request history; request pause/replay "
           "resources remain available\n"
           "       --context-store DIR keeps retained sessions on disk so a restart or crash does "
           "not lose the context cache; it needs a nonzero Host context budget (Qwen3.8-Flash-Next: "
           "or an NVMe tier). "
           "--context-store-max-gib N bounds the store (default: half the volume's free "
           "space; with --context-store-peer a chunk shared by hard link counts as its size "
           "divided by the engines holding it, so N is this engine's share of the physical "
           "disk); --context-store-ttl-hours N removes sessions unused that long (default 168, "
           "0 keeps them until space is needed); --context-store-idle-seconds N writes a session "
           "unused that long in the background (default 30, 0 writes only at shutdown); "
           "--context-store-quiet-seconds N writes nothing in the background until the server has "
           "had no request for N s (then streamed from the cache a chunk at a time; no write-on-evict; "
           "shutdown and unload still write; default 0, off), for a box where disk writes and RAM "
           "must not compete with serving; "
           "--context-store-memory-mib N is the most RAM the store may hold while serving, on top of "
           "the host cache: sessions on their way to the disk and being read back (default 16384); "
           "--context-store-buffer-mib N bounds the RAM images waiting for the background writer may "
           "take (default: Qwen3.8-Flash-Next and Qwen4 plan up to 2048 in the RAM ledger, others "
           "no bound; an image that does not fit is streamed once the server is idle, or for an "
           "eviction recomputed; the other models cannot stream, so a session larger than the bound "
           "is never stored); "
           "--context-store-restore-seconds N bounds start-up restoring (of sessions on disk; a "
           "bucket's are downloaded when a request asks for one) and a request's wait for its "
           "stored session, a download included (default 120); "
           "--context-store-flush-seconds N bounds the write at shutdown (default 60; a router unload "
           "writes first within the smaller of this and 20 s); "
           "--context-store-compress writes new chunks zstd-compressed (about 8% smaller; "
           "off by default), on disk and in the bucket; chunks of both kinds are always read; "
           "--context-store-peer DIR (repeatable) imports the sessions another engine on this "
           "box keeps in its store directory (same volume; hard links, nothing copied) every "
           "--context-store-peer-poll-ms (default 250), so a conversation one engine finished "
           "resumes on the other; each engine needs its own --context-store directory, and a "
           "short --context-store-idle-seconds (1-2) lets the other engine see a turn soon\n"
           "       --context-store-s3-endpoint URL and --context-store-s3-bucket NAME keep a copy of "
           "the store in an S3-compatible bucket (off by default): sessions are uploaded in the "
           "background, sessions other engines wrote become visible and are fetched when needed, "
           "and the bucket outlives this machine. Credentials are read from "
           "NINFER_S3_ACCESS_KEY_ID and NINFER_S3_SECRET_ACCESS_KEY (or AWS_ACCESS_KEY_ID and "
           "AWS_SECRET_ACCESS_KEY; AWS_SESSION_TOKEN is honoured), never from the command line. "
           "--context-store-s3-prefix P namespaces the keys (a shared bucket); "
           "--context-store-s3-region R defaults to us-east-1. Expiry is the bucket's lifecycle "
           "rule: use a 7-day expiration on the prefix. "
           "--context-store-s3-upload-delay-seconds N waits that long before uploading a written "
           "session (default 30): each turn's write supersedes the last, so a burst of turns is "
           "uploaded once, and earlier turns are deleted from the bucket; shutdown uploads at once\n"
           "       --no-exit-on-engine-failure keeps the process alive when the Engine latches "
           "unavailable after repeated worker failures; by default it logs FATAL and exits with "
           "status 3 after a short grace period so a supervisor can restart it\n"
           "       context defaults: device-state=max-concurrency; Host budget is resolved from "
           "8192 MiB plus eight native StateImages\n"
           "       --device-state-slots is extra capacity beyond active lanes; "
           "--host-context-mib bounds shared Host State/KV and in-flight storage in MiB\n"
           "       --host-context-mib accepts decimal MiB values that resolve to whole bytes\n"
           "       --auto-host-cache sizes the Host context budget from the host memory free after "
           "the model loads (all but --host-cache-reserve-mib, default 3072); it replaces "
           "--host-context-mib\n"
           "       --host-cache-max-mib N caps what --auto-host-cache pins, for machines whose "
           "memory other tenants share (default: no cap)\n"
           "       --host-cache-percent N caps it at N% (1-100) of the machine's total memory (or "
           "its container's limit) whatever is free at startup; the smallest of this, the cap and "
           "the free memory less the reserve applies. With vision on, the reserve also covers "
           "--media-cache-mib and --media-live-mib\n"
           "       --host-pause-reserve-mib N keeps N MiB of the Host context budget for pause "
           "snapshots (a request paused for memory, or a prefill yielding to the queue): cached "
           "history never fills it, so a pause saves its progress without evicting anything. Off "
           "by default\n"
           "       --default-thinking-budget caps model-origin thinking for enabled requests; "
           "control tokens count toward the request output limit\n"
           "       --reasoning-loop off (default), stop or conclude: every 512 thinking tokens, "
           "check whether 25% of the last 2,000 words repeat 12-word passages seen 3 times; stop "
           "ends the reply as length, conclude closes the thinking with the early-close guidance "
           "and lets the model answer\n"
           "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
           "       --tolerant-tool-calls repairs tool calls the model wrote with broken markup "
           "instead of returning them as plain text. Turn it on when an agent shows raw "
           "<tool_call> text where a tool should have run. It affects only requests sent with "
           "\"tool_constraints\": \"auto\"; the default constrained tool calls are always exact. "
           "It keeps the complete calls and drops what follows them, repairs a mangled call "
           "opener, and passes on a call to an undeclared tool name for the client to reject. "
           "It never runs a call whose argument was cut off, and keeps a call missing its "
           "closing tags only when the model ended its turn itself. Off by default\n"
           "       --graft NAME=PATH loads a phantom-kv prefill graft (a safetensors container with a "
           ".json sidecar beside it); a request selecting it with \"graft\": \"NAME\" runs as if the "
           "graft's hidden turn preceded its own messages. On the dense Qwen models a GGUF PATH is a "
           "control vector instead (GLP or llama.cpp layout, e.g. a refusal-direction vector, with "
           "GLP's mode and scales), and a request selecting it runs with the vector applied to the "
           "model's residual stream after each layer it names. On Qwen3.8-Flash-Next every PATH is "
           "a refusal direction: each direction.N is normalised and projected out after block N, "
           "and GLP keys (mode, alpha, scales) are not read. A request may join one prompt "
           "graft and one vector with '+' (\"graft\": \"persona+uncensored\"). Repeatable\n"
           "       --default-graft NAME[+NAME] applies loaded grafts to every request that states "
           "none; a request opts out with \"graft\": \"\"\n"
           "       --lora NAME=PATH loads a PEFT LoRA adapter (a directory with adapter_config.json "
           "and adapter_model.safetensors) for the dense Qwen3.5 / 3.6 / 3.8 models, Qwen3.6-35B-A3B, "
           "Qwen3.8-Flash-Next and the Qwen4 models; a request selecting it with \"lora\": \"NAME\" "
           "runs with it, others run the base model. Dense targets: the full-attention q/k/v/o_proj "
           "and the MLP gate/up/down_proj (adapted decode rounds run as a second set of CUDA graphs). "
           "Flash-Next and Qwen4 targets: linear_attn.out_proj, self_attn.o_proj, the shared "
           "expert's down_proj, lm_head (the logits) and a routed_ablation.safetensors "
           "(tools/flash_next/lora_to_peft.py). "
           "Repeatable, at most 8\n"
           "       --default-lora NAME applies a loaded adapter to every request that states none; "
           "a request opts out with \"lora\": \"\"\n"
           "       --reasoning-effort is the effort of thinking-enabled requests that state none; "
           "request values override it; like request values, minimal runs as low and high/max as "
           "xhigh\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       --version prints the build version and exits.\n";
}

// "1,2,3" selects the ordered devices the model's pipeline stages run on; the first also holds the
// embedding, head and round state. One entry is accepted and is equivalent to --device. The engine
// validates matching compute capability at startup; this only parses the shape.
constexpr std::size_t kMaximumDevices = 8;
std::vector<int> parse_device_list(std::string_view value) {
    std::vector<int> devices;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string_view piece =
            value.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                                : comma - start);
        if (piece.empty()) { throw std::invalid_argument("--devices entries must not be empty"); }
        const std::string entry(piece);
        devices.push_back(parse_nonnegative_int(entry.c_str(), "devices"));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (devices.empty() || devices.size() > kMaximumDevices) {
        throw std::invalid_argument("--devices takes between one and " +
                                    std::to_string(kMaximumDevices) + " CUDA device ids");
    }
    // Repeated ids are deliberately permitted: they put several stages on one card, which saves no
    // memory but exercises the whole split path on a single-GPU machine.
    return devices;
}

// "30,34": the layers each pipeline stage owns, one count per device in --devices. Whether they add
// up to the model's layers is checked when the model loads; this only parses the shape.
std::vector<std::uint32_t> parse_stage_layers(std::string_view text) {
    std::vector<std::uint32_t> counts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string_view piece =
            text.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                               : comma - start);
        if (piece.empty()) { throw std::invalid_argument("--stage-layers entries must not be empty"); }
        const std::string entry(piece);
        const int count = parse_nonnegative_int(entry.c_str(), "stage-layers");
        if (count == 0) { throw std::invalid_argument("--stage-layers counts must be positive"); }
        counts.push_back(static_cast<std::uint32_t>(count));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    return counts;
}

namespace {

// Where an argument word came from: the command line, or a --config file's key.
struct WordOrigin {
    std::string file;   // the --config path as given, or kTunedOrigin; empty for the command line
    std::string key;    // the file's key (file words only)
    bool value = false; // a file word that is its key's value, not the flag
};

// The source the tuned settings are named by (serving_profile.h).
constexpr const char* kTunedOrigin = kTunedSettingsSource;

// A word no flag matches; --config tells its own unknown keys apart from it.
struct UnknownArgument : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
// A flag given last, with no value after it.
struct MissingValue : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
// A refusal that already names the config file and its key.
struct ConfigError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

std::vector<std::string> redacted(const std::vector<std::string>& words) {
    std::vector<std::string> out;
    out.reserve(words.size());
    for (const std::string& word : words) {
        const bool secret =
            !out.empty() && (out.back() == "--api-key" || out.back() == "--admin-key");
        out.push_back(secret ? "<redacted>" : word);
    }
    return out;
}

ProfileMode parse_profile_mode(std::string_view text) {
    if (text == "auto") { return ProfileMode::Auto; }
    if (text == "tuned") { return ProfileMode::Tuned; }
    if (text == "none") { return ProfileMode::None; }
    throw std::invalid_argument("--profile takes auto, tuned or none");
}

// --prefer OPTION[=VALUE]
struct Preference {
    std::string option;
    std::string value; // empty for a switch
    bool from_file = false;
};

Preference parse_preference(std::string_view text) {
    const std::size_t equals = text.find('=');
    Preference out{.option = std::string(text.substr(0, equals))};
    if (equals != std::string_view::npos) { out.value = text.substr(equals + 1); }
    const bool takes_value = out.option == "spec" || out.option == "draft-tokens" || out.option == "sleep-idle-seconds";
    if (!takes_value && out.option != "model-suspend") {
        throw std::invalid_argument("--prefer takes spec=METHOD, draft-tokens=N, model-suspend or sleep-idle-seconds=N");
    }
    if (takes_value == out.value.empty() || (!takes_value && equals != std::string_view::npos)) {
        throw std::invalid_argument("--prefer " + out.option + (takes_value ? " needs a value: --prefer " + out.option + "=VALUE" : " takes no value"));
    }
    return out;
}

// The flag loop and the cross-checks, over the words --config expanded. `current` is the word the
// loop is at, or npos once it is done, so a refusal can be blamed on a file's key.
ServeOptions parse_arguments(int argc, char** argv, const std::vector<WordOrigin>& origins,
                             std::size_t& current) {
    ServeOptions options;
    product::SpeculativeCliGiven given; // the speculative options on the command line (an omitted one may take a default)
    bool kv_capacity_explicit  = false;
    bool device_explicit       = false;
    bool context_store_tuning  = false;
    bool host_reserve_explicit = false;
    bool host_max_explicit     = false;
    bool history_max_explicit  = false;
    bool host_percent_explicit = false;
    bool cpu_verify_workers_set = false;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    // Router mode starts with an option: the models come from --models-dir or --models-preset.
    const bool artifact_given = std::string_view(argv[1]).substr(0, 2) != "--";
    if (artifact_given) { options.artifact_path = argv[1]; }
    // Router options apply to the router; every other argument is passed on to each model.
    const auto router_option = [](std::string_view arg) {
        return arg == "--models-dir" || arg == "--models-preset" || arg == "--models-max" ||
               arg == "--sleep-idle-seconds" || arg == "--unload-idle-seconds";
    };
    // Flags that only mean something to a router (--sleep-idle-seconds also works on one model).
    std::string router_only_flag;
    for (int i = artifact_given ? 2 : 1; i < argc; ++i) {
        const std::string_view word = argv[i];
        if (router_option(word)) {
            if (word == "--models-max" || word == "--unload-idle-seconds") {
                router_only_flag = std::string(word);
            }
            ++i;
            continue;
        }
        if (word == "--models-autoload" || word == "--no-models-autoload") {
            router_only_flag = std::string(word);
            continue;
        }
        options.model_arguments.emplace_back(word);
    }
    // A file's flag takes only its own value, never the next key or the command line's next word.
    const auto value_follows = [&](int at) {
        return at + 1 < argc && (origins[static_cast<std::size_t>(at)].file.empty() ||
                                 origins[static_cast<std::size_t>(at) + 1].value);
    };
    for (int i = artifact_given ? 2 : 1; i < argc; ++i) {
        const std::string arg    = argv[i];
        const WordOrigin& origin = origins[static_cast<std::size_t>(i)];
        current                  = static_cast<std::size_t>(i);
        if (origin.value) {
            // A file's value the flag before it did not take: that flag is a switch.
            throw ConfigError(origin.file + ": \"" + origin.key + "\" does not take the value \"" +
                              arg + "\"; set it to true or false");
        }
        if (arg.rfind("--", 0) == 0) {
            options.setting_sources[arg] = origin.file.empty() ? "cli" : origin.file;
        }
        const auto require_value = [&](const char* flag) -> const char* {
            if (!value_follows(i)) {
                if (!origin.file.empty()) {
                    throw ConfigError(origin.file + ": \"" + origin.key + "\" needs a value");
                }
                throw MissingValue(std::string(flag) + " needs a value");
            }
            return argv[++i];
        };
        // The context store and lossy prefill options are parsed in chains of their own: MSVC
        // refuses an if/else-if chain nested past its limit (C1061), and the one below is long.
        if (arg.rfind("--context-store", 0) == 0) {
            if (arg == "--context-store") {
                options.context_store_path = require_value("--context-store");
                if (options.context_store_path.empty()) {
                    throw std::invalid_argument("--context-store must not be empty");
                }
            } else if (arg == "--context-store-max-gib") {
                const std::uint64_t gib =
                    parse_u64(require_value("--context-store-max-gib"), "context-store-max-gib");
                if (gib == 0 || gib > (std::numeric_limits<std::uint64_t>::max() >> 30)) {
                    throw std::invalid_argument("--context-store-max-gib is out of range");
                }
                options.context_store_max_gib = gib;
            } else if (arg == "--context-store-ttl-hours") {
                options.context_store_ttl_hours = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--context-store-ttl-hours"), "context-store-ttl-hours"));
                context_store_tuning = true;
            } else if (arg == "--context-store-idle-seconds") {
                options.context_store_idle_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--context-store-idle-seconds"), "context-store-idle-seconds"));
                context_store_tuning = true;
            } else if (arg == "--context-store-quiet-seconds") {
                options.context_store_quiet_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--context-store-quiet-seconds"), "context-store-quiet-seconds"));
                context_store_tuning = true;
            } else if (arg == "--context-store-buffer-mib") {
                const auto mib = parse_u64(require_value("--context-store-buffer-mib"), "context-store-buffer-mib");
                if (mib > (std::uint64_t{1} << 24U)) {
                    throw std::invalid_argument("--context-store-buffer-mib is out of range");
                }
                options.context_store_buffer_mib = mib;
                context_store_tuning = true;
            } else if (arg == "--context-store-memory-mib") {
                const auto mib = parse_u64(require_value("--context-store-memory-mib"), "context-store-memory-mib");
                if (mib == 0 || mib > (std::uint64_t{1} << 24U)) {
                    throw std::invalid_argument("--context-store-memory-mib is out of range");
                }
                options.context_store_memory_mib = mib;
                context_store_tuning             = true;
            } else if (arg == "--context-store-restore-seconds") {
                options.context_store_restore_seconds = static_cast<std::uint32_t>(
                    parse_nonnegative_int(require_value("--context-store-restore-seconds"),
                                          "context-store-restore-seconds"));
                context_store_tuning = true;
            } else if (arg == "--context-store-flush-seconds") {
                options.context_store_flush_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--context-store-flush-seconds"), "context-store-flush-seconds"));
                context_store_tuning = true;
            } else if (arg == "--context-store-peer") {
                const std::string directory = require_value("--context-store-peer");
                if (directory.empty()) { throw std::invalid_argument("--context-store-peer needs a directory"); }
                options.context_store_peers.emplace_back(directory);
                context_store_tuning = true;
            } else if (arg == "--context-store-peer-poll-ms") {
                options.context_store_peer_poll_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--context-store-peer-poll-ms"), "context-store-peer-poll-ms"));
                if (options.context_store_peer_poll_ms == 0) {
                    throw std::invalid_argument("--context-store-peer-poll-ms must be at least 1");
                }
                context_store_tuning = true;
            } else if (arg == "--context-store-compress") {
                options.context_store_compress = true;
                context_store_tuning           = true;
            } else if (arg == "--context-store-s3-endpoint") {
                options.context_store_s3_endpoint = require_value("--context-store-s3-endpoint");
                context_store_tuning              = true;
            } else if (arg == "--context-store-s3-bucket") {
                options.context_store_s3_bucket = require_value("--context-store-s3-bucket");
                context_store_tuning            = true;
            } else if (arg == "--context-store-s3-prefix") {
                options.context_store_s3_prefix = require_value("--context-store-s3-prefix");
                context_store_tuning            = true;
            } else if (arg == "--context-store-s3-region") {
                options.context_store_s3_region = require_value("--context-store-s3-region");
                context_store_tuning            = true;
            } else if (arg == "--context-store-s3-upload-delay-seconds") {
                options.context_store_s3_upload_delay_seconds =
                    static_cast<std::uint32_t>(parse_nonnegative_int(
                        require_value("--context-store-s3-upload-delay-seconds"),
                        "context-store-s3-upload-delay-seconds"));
                context_store_tuning = true;
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
            continue;
        }
        if (arg.rfind("--lossy-prefill-", 0) == 0) {
            if (arg == "--lossy-prefill-min-tokens") {
                options.lossy_prefill.min_tokens = static_cast<std::uint32_t>(
                    parse_nonnegative_int(require_value("--lossy-prefill-min-tokens"),
                                          "lossy-prefill-min-tokens"));
            } else if (arg == "--lossy-prefill-keep") {
                options.lossy_prefill.keep_fraction = parse_float_in(
                    require_value("--lossy-prefill-keep"), "lossy-prefill-keep", 0.0F, 1000.0F);
            } else if (arg == "--lossy-prefill-filter-layer") {
                options.lossy_prefill.filter_layer = static_cast<std::uint32_t>(
                    parse_nonnegative_int(require_value("--lossy-prefill-filter-layer"),
                                          "lossy-prefill-filter-layer"));
            } else if (arg == "--lossy-prefill-block") {
                options.lossy_prefill.block_tokens = static_cast<std::uint32_t>(
                    parse_nonnegative_int(require_value("--lossy-prefill-block"), "lossy-prefill-block"));
            } else if (arg == "--lossy-prefill-recent") {
                options.lossy_prefill.recent_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--lossy-prefill-recent"), "lossy-prefill-recent"));
            } else if (arg == "--lossy-prefill-head") {
                options.lossy_prefill.head_tokens = static_cast<std::uint32_t>(
                    parse_nonnegative_int(require_value("--lossy-prefill-head"), "lossy-prefill-head"));
            } else if (arg == "--lossy-prefill-query-rows") {
                options.lossy_prefill.query_rows = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--lossy-prefill-query-rows"), "lossy-prefill-query-rows"));
            } else if (arg == "--lossy-prefill-pool-window") {
                options.lossy_prefill.pool_window = static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--lossy-prefill-pool-window"), "lossy-prefill-pool-window"));
            } else if (arg == "--lossy-prefill-skip") {
                options.lossy_prefill.skip_fraction = parse_float_in(
                    require_value("--lossy-prefill-skip"), "lossy-prefill-skip", 0.0F, 1000.0F);
            } else if (arg == "--lossy-prefill-scout-a4") {
                options.lossy_prefill.scout_a4 = true;
            } else if (arg == "--lossy-prefill-strategy") {
                const std::string value = require_value("--lossy-prefill-strategy");
                if (value == "select") {
                    options.lossy_prefill.strategy = LossyStrategy::Select;
                } else if (value == "summary") {
                    options.lossy_prefill.strategy = LossyStrategy::Summary;
                } else {
                    throw std::invalid_argument("--lossy-prefill-strategy must be select or summary");
                }
            } else if (arg == "--lossy-prefill-summary-max-tokens") {
                options.lossy_prefill.summary_max_tokens = static_cast<std::uint32_t>(
                    parse_nonnegative_int(require_value("--lossy-prefill-summary-max-tokens"),
                                          "lossy-prefill-summary-max-tokens"));
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
            continue;
        }
        // The main chain is split in two: MSVC refuses an if/else-if chain nested past its limit (C1061).
        bool handled_first_half = true;
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--admin-key") {
            options.admin_key = require_value("--admin-key");
            // An empty one (an unset variable in a launcher) would leave the admin routes open.
            if (options.admin_key.empty()) {
                throw std::invalid_argument("--admin-key must not be empty");
            }
        } else if (arg == "--allowed-host") {
            const std::string_view name = require_value("--allowed-host");
            // Only what the Host check can match: the port is not compared, and a scheme, path,
            // wildcard or userinfo would never match anything.
            if (!valid_allowed_host(name)) {
                throw std::invalid_argument(
                    "--allowed-host '" + std::string(name) +
                    "' is not a host name or address (no scheme, port, path or wildcard), e.g. "
                    "--allowed-host gpubox.lan");
            }
            options.allowed_hosts.emplace_back(name);
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--fit-context") {
            options.fit_context_floor = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--fit-context"), "fit-context"));
            if (options.fit_context_floor == 0) {
                throw std::invalid_argument("--fit-context must be positive");
            }
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
            options.max_concurrency_given = true;
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
            options.prefill_chunk_explicit = true;
        } else if (arg == "--progress-anchor-tokens") {
            options.progress_anchor_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--progress-anchor-tokens"), "progress-anchor-tokens"));
        } else if (arg == "--prefill-stall-budget-ms") {
            options.prefill_schedule.stall_budget_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-stall-budget-ms"),
                                      "prefill-stall-budget-ms"));
        } else if (arg == "--request-log-lossy-detail") {
            options.request_log_lossy_detail = true;
        } else if (arg == "--yield-long-prefill-ms") {
            options.prefill_schedule.yield_remaining_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--yield-long-prefill-ms"),
                                      "yield-long-prefill-ms"));
        } else if (arg == "--prefill-decode-share") {
            options.prefill_schedule.decode_share_percent = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-decode-share"),
                                      "prefill-decode-share"));
        } else if (arg == "--prefill-order") {
            const std::string_view order = require_value("--prefill-order");
            if (order == "rotate") {
                options.prefill_schedule.order = PrefillOrder::Rotate;
            } else if (order == "shortest") {
                options.prefill_schedule.order = PrefillOrder::Shortest;
            } else {
                throw std::invalid_argument("--prefill-order must be rotate or shortest");
            }
        } else if (arg == "--prefill-batch-tokens") {
            options.prefill_schedule.batch_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-batch-tokens"),
                                      "prefill-batch-tokens"));
        } else if (arg == "--prefill-layer-slices") {
            options.prefill_schedule.layer_slices = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-layer-slices"),
                                      "prefill-layer-slices"));
        } else if (arg == "--progress-anchors-shared") {
            options.progress_anchors_shared = true;
        } else if (arg == "--context-cost-presets") {
            options.context_cost_presets = require_value("--context-cost-presets");
            if (options.context_cost_presets.empty()) {
                throw std::invalid_argument("--context-cost-presets must not be empty");
            }
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--device-state-slots") {
            options.context_cache.device_state_slots = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--device-state-slots"), "device-state-slots"));
        } else if (arg == "--host-context-mib") {
            options.context_cache.host_capacity_bytes =
                parse_host_context_mib(require_value("--host-context-mib"));
        } else if (arg == "--auto-host-cache") {
            options.context_cache.auto_host_cache = true;
        } else if (arg == "--host-cache-reserve-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--host-cache-reserve-mib"), "host-cache-reserve-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--host-cache-reserve-mib is out of range");
            }
            options.context_cache.host_cache_reserve_bytes = static_cast<std::size_t>(mib << 20);
            host_reserve_explicit                          = true;
        } else if (arg == "--host-pause-reserve-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--host-pause-reserve-mib"), "host-pause-reserve-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--host-pause-reserve-mib is out of range");
            }
            options.context_cache.host_pause_reserve_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--host-cache-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--host-cache-max-mib"), "host-cache-max-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--host-cache-max-mib is out of range");
            }
            options.context_cache.host_cache_max_bytes = static_cast<std::size_t>(mib << 20);
            host_max_explicit                          = true;
        } else if (arg == "--host-cache-percent") {
            const std::uint64_t percent =
                parse_u64(require_value("--host-cache-percent"), "host-cache-percent");
            if (percent < 1 || percent > 100) {
                throw std::invalid_argument("--host-cache-percent must be in [1,100]");
            }
            options.context_cache.host_cache_percent = static_cast<std::uint32_t>(percent);
            host_percent_explicit                    = true;
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--history") {
            options.history_path = require_value("--history");
            if (options.history_path.empty()) {
                throw std::invalid_argument("--history must not be empty");
            }
        } else if (arg == "--history-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--history-max-mib"), "history-max-mib");
            if (mib < (kMinimumHistoryMaxBytes >> 20) || mib > (1ULL << 20)) {
                throw std::invalid_argument("--history-max-mib must be in [" +
                                            std::to_string(kMinimumHistoryMaxBytes >> 20) +
                                            ",1048576]");
            }
            options.history_max_bytes = mib << 20;
            history_max_explicit      = true;
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--reply-replay-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--reply-replay-mib"), "reply-replay-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--reply-replay-mib is out of range");
            }
            options.reply_replay_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
            device_explicit = true;
        } else if (arg == "--devices") {
            options.devices = parse_device_list(require_value("--devices"));
        } else if (arg == "--stage-layers") {
            options.stage_layers = parse_stage_layers(require_value("--stage-layers"));
        } else if (arg == "--kv-dtype") {
            const char* form = require_value("--kv-dtype");
            // The last --kv-dtype wins: each form resets the other field.
            if (std::string_view(form) == "fp16" || std::string_view(form) == "fp32") { // Inkling-2's KV rings
                options.kv_rings          = std::string_view(form) == "fp16" ? KvRings::FP16 : KvRings::FP32;
                options.kv_cache          = KvCacheStorage::BFloat16;
                options.kv_layers.clear();
                options.kv_cache_explicit = false;
            } else if (is_kv_layer_spec(form)) { // a per-layer mix of the INT8 family
                std::vector<KvCacheStorage> layers = parse_kv_layer_spec(form);
                options.kv_cache          = layers.size() == 1 ? layers.front() : KvCacheStorage::Int8Group64;
                options.kv_layers         = layers.size() == 1 ? std::vector<KvCacheStorage>{} : std::move(layers);
                options.kv_rings          = KvRings::Default;
                options.kv_cache_explicit = true;
            } else {
                options.kv_cache          = parse_kv_format(form);
                options.kv_layers.clear();
                options.kv_rings          = KvRings::Default;
                options.kv_cache_explicit = true;
            }
        } else if (arg == "--kv-value-means") {
            options.kv_value_means = require_value("--kv-value-means");
            if (options.kv_value_means.empty()) {
                throw std::invalid_argument("--kv-value-means needs auto, off or a means file");
            }
        } else if (arg == "--prefill-math") {
            const std::string_view form = require_value("--prefill-math");
            if (form != "tc" && form != "fp32") { throw std::invalid_argument("invalid --prefill-math (tc or fp32): " + std::string(form)); }
            options.prefill_math = form == "tc" ? PrefillMath::TensorCores : PrefillMath::FP32;
        } else if (arg == "--speed") {
            const std::string_view v = require_value("--speed");
            if (v != "exact" && v != "fast") { throw std::invalid_argument("invalid --speed (exact or fast): " + std::string(v)); }
            options.speed_fast = v == "fast";
        } else if (arg == "--dense-q8") {
            options.dense_q8 = parse_dense_q8(require_value("--dense-q8"));
        } else if (arg == "--mxfp8-experts") {
            options.experts_mxfp8 = parse_experts_mxfp8(require_value("--mxfp8-experts"));
        } else if (arg == "--no-split-attention") {
            options.split_attention = false;
        } else if (arg == "--spec") {
            given.backend      = true;
            options.spec_given = true;
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            given.draft_tokens               = true;
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--draft-model") {
            options.speculative.draft_model = require_value("--draft-model");
        } else if (arg == "--dspark-window") {
            const char* form = require_value("--dspark-window");
            options.speculative.dspark_window_explicit = true;
            options.speculative.dspark_window = std::string_view(form) == "auto"
                                                    ? SpeculativeOptions::kDSparkWindowAuto
                                                    : static_cast<std::uint32_t>(parse_nonnegative_int(form, "dspark-window"));
        } else if (arg == "--draft-min-p") {
            given.draft_min_p               = true;
            options.speculative.draft_min_p = parse_float_in(require_value("--draft-min-p"), "draft-min-p", 0.0f, 1.0f);
        } else if (arg == "--dspark-adaptive") {
            given.dspark_adaptive  = true;
            const std::string_view form = require_value("--dspark-adaptive");
            if (form != "on" && form != "off") { throw std::invalid_argument("--dspark-adaptive takes on or off"); }
            options.speculative.dspark_adaptive = form == "on";
        } else if (arg == "--ngram-draft-tokens") {
            options.speculative.ngram_draft_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--ngram-draft-tokens"), "ngram-draft-tokens"));
        } else if (arg == "--mtp-batch-drafts") {
            product::parse_mtp_batch_drafts(require_value("--mtp-batch-drafts"), options.speculative);
        } else if (arg == "--draft-tree") {
            const std::string_view form = require_value("--draft-tree");
            if (form == "auto") {
                options.speculative.draft_tree = SpeculativeOptions::DraftTree::Auto;
            } else if (form == "on") {
                options.speculative.draft_tree = SpeculativeOptions::DraftTree::On;
            } else if (form == "off") {
                options.speculative.draft_tree = SpeculativeOptions::DraftTree::Off;
            } else {
                throw std::invalid_argument("--draft-tree takes auto, on or off");
            }
        } else if (arg == "--adaptive-draft-tokens") {
            options.speculative.adaptive_draft_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--adaptive-draft-tokens"), "adaptive-draft-tokens"));
        } else if (arg == "--ngram-min-match") {
            options.speculative.ngram_min_match = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--ngram-min-match"), "ngram-min-match"));
        } else if (arg == "--relaxed-drafting") {
            // The value is optional: a number in [0,1] when the next argument is one.
            options.relaxed_drafting = ninfer::kRelaxedDraftingDefault;
            if (value_follows(i) && looks_like_number(argv[i + 1])) {
                options.relaxed_drafting =
                    parse_float_in(argv[++i], "relaxed-drafting", 0.0f, 1.0f);
            }
        } else if (arg == "--draft-context-rows") {
            const int rows =
                parse_nonnegative_int(require_value("--draft-context-rows"), "draft-context-rows");
            if (static_cast<std::uint32_t>(rows) > ninfer::kMaximumDraftContextRows) {
                throw std::invalid_argument("--draft-context-rows N must be in [0," +
                                            std::to_string(ninfer::kMaximumDraftContextRows) +
                                            "]");
            }
            options.draft_context_rows = static_cast<std::uint32_t>(rows);
        } else {
            handled_first_half = false;
        }
        if (handled_first_half) { continue; }
        if (arg == "--max-output-tokens") {
            options.max_output_tokens =
                parse_nonnegative_int(require_value("--max-output-tokens"), "max-output-tokens");
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
        } else if (arg == "--default-thinking-budget") {
            const std::uint64_t budget =
                parse_u64(require_value("--default-thinking-budget"), "default-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--default-thinking-budget is out of range");
            }
            options.default_thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--reasoning-loop") {
            options.reasoning_loop =
                product::parse_reasoning_loop_action(require_value("--reasoning-loop"));
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--vision-residency") {
            const std::string_view mode = require_value("--vision-residency");
            if (mode == "resident") {
                options.vision_residency = VisionResidency::Resident;
            } else if (mode == "overlay") {
                options.vision_residency = VisionResidency::Overlay;
            } else {
                throw std::invalid_argument("--vision-residency must be resident or overlay");
            }
        } else if (arg == "--vision-max-merged") {
            const std::uint64_t merged =
                parse_u64(require_value("--vision-max-merged"), "vision-max-merged");
            if (merged < 64 || merged > 16384) {
                throw std::invalid_argument("--vision-max-merged must be in [64, 16384]");
            }
            options.vision_max_merged_tokens = static_cast<std::uint32_t>(merged);
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--ngram-volume") {
            options.flash_next.ngram_volume_path = require_value("--ngram-volume");
        } else if (arg == "--engram-dir") {
            options.flash_next.engram_dir = require_value("--engram-dir");
        } else if (arg == "--ngram-keepalive-ms") {
            const int ms = parse_nonnegative_int(require_value("--ngram-keepalive-ms"), "ngram-keepalive-ms");
            if (static_cast<std::uint32_t>(ms) > kNgramKeepaliveWindowMs) {
                throw std::invalid_argument("--ngram-keepalive-ms must be in [0, " +
                                            std::to_string(kNgramKeepaliveWindowMs) +
                                            "]: keep-alive reads run only for a minute after a request");
            }
            options.flash_next.ngram_keepalive_ms     = static_cast<std::uint32_t>(ms);
            options.flash_next.ngram_keepalive_ms_set = true;
        } else if (arg == "--ngram-ram-mib") {
            const std::string value = require_value("--ngram-ram-mib");
            if (value == "auto") {
                options.flash_next.ngram_ram_bytes = FlashNextOptions::kNgramRamAuto;
            } else {
                const std::uint64_t mib = parse_u64(value.c_str(), "ngram-ram-mib");
                if (mib > (std::uint64_t{1} << 30)) { throw std::invalid_argument("--ngram-ram-mib is too large"); }
                options.flash_next.ngram_ram_bytes = mib << 20U;
            }
        } else if (arg == "--shared-expert-stream") {
            options.flash_next.shared_expert_stream = true;
        } else if (arg == "--mtp-constrained") {
            options.flash_next.mtp_constrained = true;
        } else if (arg == "--no-mtp-constrained") {
            options.flash_next.mtp_constrained = false;
        } else if (arg == "--mtp-joint-acceptance") {
            options.flash_next.mtp_joint_acceptance = true;
        } else if (arg == "--mtp-staged-drafts") {
            options.flash_next.mtp_staged_drafts = true;
        } else if (arg == "--mtp-draft-vocab") {
            options.flash_next.mtp_draft_vocab = require_value("--mtp-draft-vocab");
            if (options.flash_next.mtp_draft_vocab.empty()) {
                throw std::invalid_argument("--mtp-draft-vocab needs PATH, auto or off");
            }
        } else if (arg == "--mtp-rows-verify") {
            options.flash_next.mtp_rows_verify = true;
        } else if (arg == "--ngram-prefetch") {
            options.flash_next.ngram_prefetch = true;
        } else if (arg == "--gdn-head-map") {
            options.flash_next.gdn_head_map = true;
        } else if (arg == "--moe-precast-input") {
            options.flash_next.moe_precast_input = true;
        } else if (arg == "--moe-gate-up-registers") {
            options.flash_next.moe_gate_up_registers = true;
        } else if (arg == "--moe-fused-route") {
            options.flash_next.moe_fused_route = true;
        } else if (arg == "--cpu-verify-misses") {
            options.flash_next.cpu_verify_misses = true;
        } else if (arg == "--gdn-async-commit") {
            options.flash_next.gdn_async_commit = true;
        } else if (arg == "--hc-int8") {
            options.flash_next.hc_int8 = true;
        } else if (arg == "--hc-fused-read") {
            options.flash_next.hc_fused_read = true;
        } else if (arg == "--no-hc-int8") {
            options.flash_next.no_hc_int8 = true;
        } else if (arg == "--ngram-flag-wait") {
            options.flash_next.ngram_flag_wait = true;
        } else if (arg == "--partial-ram-residency") {
            options.flash_next.partial_ram_residency = true;
        } else if (arg == "--ggml-decode-mma") {
            options.flash_next.ggml_decode_mma = true;
        } else if (arg == "--prefill-cpu-share") {
            options.flash_next.prefill_cpu_share = parse_share(require_value("--prefill-cpu-share"));
        } else if (arg == "--prefill-cpu-max-columns") {
            const int columns = parse_nonnegative_int(require_value("--prefill-cpu-max-columns"), "prefill-cpu-max-columns");
            constexpr int kMaxColumns = kCardProfile.cpu_split_columns; // ops::offloaded_moe::kMaxCpuSplitColumns
            if (columns < 1 || columns > kMaxColumns) {
                throw std::invalid_argument("--prefill-cpu-max-columns must be 1.." + std::to_string(kMaxColumns));
            }
            options.flash_next.prefill_cpu_max_columns     = static_cast<std::uint32_t>(columns);
            options.flash_next.prefill_cpu_max_columns_set = true;
        } else if (arg == "--prefill-cpu-all-columns") {
            const int columns = parse_nonnegative_int(require_value("--prefill-cpu-all-columns"), "prefill-cpu-all-columns");
            if (columns > 65536) { throw std::invalid_argument("--prefill-cpu-all-columns must be at most 65536"); }
            options.flash_next.prefill_cpu_all_columns = static_cast<std::uint32_t>(columns);
        } else if (arg == "--cpu-verify-workers") {
            const int workers = parse_nonnegative_int(require_value("--cpu-verify-workers"), "cpu-verify-workers");
            if (workers < 1 || workers > 64) { throw std::invalid_argument("--cpu-verify-workers must be in [1, 64]"); }
            options.flash_next.cpu_verify_workers     = static_cast<std::uint32_t>(workers);
            options.flash_next.cpu_verify_workers_set = true;
            cpu_verify_workers_set = true;
        } else if (arg == "--hot-embedding-rows") {
            options.flash_next.hot_embedding_rows = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--hot-embedding-rows"), "hot-embedding-rows"));
        } else if (arg == "--expert-state") {
            options.flash_next.expert_state_path = require_value("--expert-state");
            if (options.flash_next.expert_state_path.empty()) {
                throw std::invalid_argument("--expert-state must not be empty");
            }
        } else if (arg == "--default-expert-state") {
            options.flash_next.default_expert_state_path = require_value("--default-expert-state");
            if (options.flash_next.default_expert_state_path.empty()) {
                throw std::invalid_argument("--default-expert-state must not be empty");
            }
        } else if (arg == "--no-expert-state") {
            options.flash_next.save_expert_state = false;
        } else if (arg == "--vram-headroom-mib") {
            options.flash_next.vram_headroom_bytes =
                parse_mib_bytes(require_value("--vram-headroom-mib"), "vram-headroom-mib");
        } else if (arg == "--ram-headroom-mib") {
            options.flash_next.ram_headroom_bytes =
                parse_mib_bytes(require_value("--ram-headroom-mib"), "ram-headroom-mib");
            options.flash_next.ram_headroom_bytes_set = true;
        } else if (arg == "--allow-unlocked-host-memory") {
            options.flash_next.allow_unlocked_host_memory = true;
        } else if (arg == "--expert-cache-mib") {
            options.flash_next.expert_cache_bytes =
                parse_mib_bytes(require_value("--expert-cache-mib"), "expert-cache-mib");
        } else if (arg == "--context-nvme-mib") {
            options.flash_next.context_nvme_bytes =
                parse_mib_bytes(require_value("--context-nvme-mib"), "context-nvme-mib");
        } else if (arg == "--no-resident-resume") {
            options.flash_next.resident_resume = false;
        } else if (arg == "--context-nvme-dir") {
            options.flash_next.context_nvme_dir = require_value("--context-nvme-dir");
            if (options.flash_next.context_nvme_dir.empty()) {
                throw std::invalid_argument("--context-nvme-dir must not be empty");
            }
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--no-exit-on-engine-failure") {
            options.exit_on_engine_failure = false;
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--lm-head-q4") {
            options.lm_head_q4 = true;
        } else if (arg == "--lm-head-q6") {
            options.lm_head_q6 = true;
        } else if (arg == "--embedding-q4") {
            options.embedding_q4 = true;
        } else if (arg == "--embedding-q6") {
            options.embedding_q6 = true;
        } else if (arg == "--mtp-experts-q4") {
            options.mtp_experts_q4 = true;
        } else if (arg == "--gdn-state-fp16") {
            options.gdn_state_fp16 = true;
        } else if (arg == "--numeric-tripwire") {
            options.numeric_tripwire = true;
        } else if (arg == "--numeric-tripwire-limit") {
            options.numeric_tripwire       = true;
            options.numeric_tripwire_limit = parse_tripwire_limit(require_value("--numeric-tripwire-limit"));
        } else if (arg == "--admission-fit-check") {
            options.admission_fit_check = true;
        } else if (arg == "--admission-affinity") {
            options.admission_affinity = true;
        } else if (arg == "--model-suspend") {
            options.suspend.enabled = true;
        } else if (arg == "--suspend-snapshot") {
            const std::string value = require_value("--suspend-snapshot");
            if (value == "pageable") {
                options.suspend.snapshot_memory = SuspendSnapshotMemory::Pageable;
            } else if (value == "pinned") {
                options.suspend.snapshot_memory = SuspendSnapshotMemory::Pinned;
            } else {
                throw std::invalid_argument("--suspend-snapshot must be pageable or pinned");
            }
        } else if (arg == "--suspend-weights") {
            const std::string value = require_value("--suspend-weights");
            if (value == "artifact") {
                options.suspend.weights = SuspendWeightSource::Artifact;
            } else if (value == "host") {
                options.suspend.weights = SuspendWeightSource::Host;
            } else {
                throw std::invalid_argument("--suspend-weights must be artifact or host");
            }
        } else if (arg == "--no-auto-resume") {
            options.suspend.auto_resume = false;
        } else if (arg == "--sleep-idle-seconds") {
            options.sleep_idle_seconds = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--sleep-idle-seconds"), "sleep-idle-seconds"));
        } else if (arg == "--unload-idle-seconds") {
            options.unload_idle_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--unload-idle-seconds"), "unload-idle-seconds"));
        } else if (arg == "--models-dir") {
            options.models_dir = require_value("--models-dir");
        } else if (arg == "--models-preset") {
            options.models_preset = require_value("--models-preset");
        } else if (arg == "--models-max") {
            options.models_max = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--models-max"), "models-max"));
        } else if (arg == "--models-autoload") {
            options.models_autoload = true;
        } else if (arg == "--no-models-autoload") {
            options.models_autoload = false;
        } else if (arg == "--mlp-a8-decode") {
            options.mlp_a8_decode = true;
        } else if (arg == "--verify-a8") {
            options.verify_a8 = true;
        } else if (arg == "--no-verify-a8") {
            options.verify_a8 = false;
        } else if (arg == "--no-prefill-a8") {
            options.prefill_a8 = false;
        } else if (arg == "--prefill-cublas") {
            options.prefill_cublas = true;
        } else if (arg == "--no-prefill-cublas") {
            options.prefill_cublas = false;
        } else if (arg == "--no-prefill-cublas-projections") {
            options.prefill_cublas_projections = false;
        } else if (arg == "--chat-template") {
            options.chat_template_path = require_value("--chat-template");
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--tolerant-tool-calls") {
            options.tolerant_tool_calls = true;
        } else if (arg == "--graft") {
            const std::string_view spec = require_value("--graft");
            const std::size_t equals    = spec.find('=');
            if (equals == 0 || equals == std::string_view::npos || equals + 1 == spec.size()) {
                throw std::invalid_argument("--graft must be NAME=PATH");
            }
            const std::string_view name = spec.substr(0, equals);
            if (name.find('+') != std::string_view::npos) {
                throw std::invalid_argument("--graft name '" + std::string(name) +
                                            "' contains '+', which joins graft names in a selection");
            }
            if (std::any_of(options.grafts.begin(), options.grafts.end(),
                            [&](const GraftSource& source) { return source.name == name; })) {
                throw std::invalid_argument("--graft '" + std::string(name) + "' is given twice");
            }
            options.grafts.push_back(GraftSource{.name = std::string(spec.substr(0, equals)),
                                                 .path = std::string(spec.substr(equals + 1))});
        } else if (arg == "--lora") {
            const std::string_view spec = require_value("--lora");
            const std::size_t equals    = spec.find('=');
            if (equals == 0 || equals == std::string_view::npos || equals + 1 == spec.size()) {
                throw std::invalid_argument("--lora must be NAME=PATH");
            }
            const std::string name(spec.substr(0, equals));
            if (std::any_of(options.loras.begin(), options.loras.end(),
                            [&](const LoraSource& source) { return source.name == name; })) {
                throw std::invalid_argument("--lora names '" + name + "' twice");
            }
            options.loras.push_back(
                LoraSource{.name = name, .path = std::string(spec.substr(equals + 1))});
        } else if (arg == "--default-lora") {
            options.default_lora = require_value("--default-lora");
            if (options.default_lora.empty()) {
                throw std::invalid_argument("--default-lora needs an adapter name");
            }
        } else if (arg == "--default-graft") {
            options.default_graft = require_value("--default-graft");
            if (options.default_graft.empty()) {
                throw std::invalid_argument("--default-graft needs a graft name");
            }
        } else if (arg == "--reasoning-effort") {
            const std::string value = require_value("--reasoning-effort");
            const std::optional<RequestedReasoningEffort> effort =
                parse_requested_reasoning_effort(value);
            if (!effort) { throw std::invalid_argument("invalid reasoning-effort: " + value); }
            if (*effort == RequestedReasoningEffort::None) {
                throw std::invalid_argument(
                    "--reasoning-effort none is not a default effort; use --no-thinking");
            }
            options.default_reasoning_effort = *effort;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--open-chat") {
            options.open_chat = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            const int top_k = parse_nonnegative_int(require_value("--top-k"), "top-k");
            if (top_k > kMaximumTopK) {
                throw std::invalid_argument("top-k must be in [0," + std::to_string(kMaximumTopK) + "]");
            }
            options.sampling_overrides.top_k = top_k;
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--profile") {
            (void)parse_profile_mode(require_value("--profile")); // applied before this loop: apply_profile
        } else if (arg == "--prefer") {
            (void)parse_preference(require_value("--prefer")); // applied before this loop; a router passes it on
        } else if (arg == "--print-settings") {
            options.print_settings = true;
        } else if (arg.rfind("--no-", 0) == 0 && droppable_setting(std::string_view(arg).substr(5))) {
            // Applied before this loop too.
        } else if (arg == "--log-level") {
            options.log_level = product::parse_log_level(require_value("--log-level"));
        } else if (!origin.file.empty()) {
            throw ConfigError(origin.file + ": unknown key \"" + origin.key + "\"");
        } else {
            // The command line trying to undo a file's switch with a negation that does not exist
            // (--no-vision against "vision": true, --thinking against "no-thinking": true).
            const std::string undone = arg.rfind("--no-", 0) == 0 ? "--" + arg.substr(5)
                                       : arg.rfind("--", 0) == 0  ? "--no-" + arg.substr(2)
                                                                  : std::string();
            for (std::size_t j = 0; !undone.empty() && j < origins.size(); ++j) {
                if (!origins[j].file.empty() && !origins[j].value && argv[j] == undone) {
                    throw ConfigError(origins[j].file + ": \"" + origins[j].key +
                                      "\" is set and has no command-line override");
                }
            }
            throw UnknownArgument("unknown argument: " + arg);
        }
    }
    current = std::string::npos;
    for (const std::string& name : graft_selection_names(options.default_graft)) {
        if (std::none_of(options.grafts.begin(), options.grafts.end(),
                         [&](const GraftSource& source) { return source.name == name; })) {
            throw std::invalid_argument("--default-graft '" + options.default_graft + "': '" + name +
                                        "' does not name a --graft");
        }
    }
    if (!options.default_lora.empty() &&
        std::none_of(options.loras.begin(), options.loras.end(), [&](const LoraSource& source) {
            return source.name == options.default_lora;
        })) {
        throw std::invalid_argument("--default-lora '" + options.default_lora +
                                    "' does not name a --lora");
    }
    if (options.loras.size() > 8) {
        throw std::invalid_argument("at most 8 --lora adapters can be loaded");
    }
    if (!kv_capacity_explicit) {
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (host_reserve_explicit && !options.context_cache.auto_host_cache) {
        throw std::invalid_argument("--host-cache-reserve-mib requires --auto-host-cache");
    }
    if (options.context_cache.host_pause_reserve_bytes &&
        options.context_cache.host_capacity_bytes &&
        options.context_cache.host_pause_reserve_bytes >= *options.context_cache.host_capacity_bytes) {
        throw std::invalid_argument("--host-pause-reserve-mib must be smaller than --host-context-mib");
    }
    if (history_max_explicit && options.history_path.empty()) {
        throw std::invalid_argument("--history-max-mib needs --history FILE");
    }
    if (host_max_explicit && !options.context_cache.auto_host_cache) {
        throw std::invalid_argument("--host-cache-max-mib requires --auto-host-cache");
    }
    if (host_percent_explicit && !options.context_cache.auto_host_cache) {
        throw std::invalid_argument("--host-cache-percent requires --auto-host-cache");
    }
    if (options.context_cache.auto_host_cache &&
        options.context_cache.host_capacity_bytes.has_value()) {
        throw std::invalid_argument(
            "--auto-host-cache sizes --host-context-mib; do not set it as well");
    }
    // History reads and writes follow --no-prefix-reuse; request pause/replay keeps the Host and
    // Device capacities, so they stay configurable either way.
    options.context_cache.enabled = options.allow_prefix_reuse;
    if (!options.devices.empty() && device_explicit) {
        throw std::invalid_argument("--device and --devices are mutually exclusive");
    }
    if (!options.stage_layers.empty() && options.devices.size() < 2) {
        throw std::invalid_argument("--stage-layers needs --devices naming more than one device");
    }
    if (options.relaxed_drafting && options.speculative.backend == SpeculativeBackend::None) {
        throw std::invalid_argument("--relaxed-drafting changes which drafts speculative decoding keeps and "
                                    "needs --spec mtp, dflash or dflash2");
    }
    if (options.draft_context_rows != 0 && options.speculative.backend == SpeculativeBackend::None) {
        throw std::invalid_argument("--draft-context-rows adds rows to the draft head's proposals and needs "
                                    "--spec mtp, dflash or dflash2");
    }
    // MTP's verification rounds: --spec mtp, or a DFlash2 release drafting beside MTP (Qwen4-35B-A3B; Inkling-2 refuses
    // these Flash-Next options itself).
    const bool mtp_rounds = options.speculative.backend == SpeculativeBackend::Mtp ||
                            (options.speculative.backend == SpeculativeBackend::DFlash2 && !options.speculative.draft_model.empty());
    if (options.flash_next.mtp_constrained.value_or(false) &&
        !mtp_rounds) {
        throw std::invalid_argument("--mtp-constrained keeps MTP speculation on for constrained requests and "
                                    "needs --spec mtp (or Qwen4's --spec dflash2 --draft-model)");
    }
    if (options.flash_next.mtp_joint_acceptance && !mtp_rounds) {
        throw std::invalid_argument("--mtp-joint-acceptance chooses how many MTP drafts a round verifies and "
                                    "needs --spec mtp (or Qwen4's --spec dflash2 --draft-model)");
    }
    if (options.flash_next.mtp_staged_drafts && !options.flash_next.mtp_joint_acceptance) {
        throw std::invalid_argument("--mtp-staged-drafts stops drafting by the joint-acceptance window and "
                                    "needs --mtp-joint-acceptance");
    }
    if (options.flash_next.mtp_rows_verify && !options.flash_next.mtp_joint_acceptance) {
        throw std::invalid_argument("--mtp-rows-verify batches draft-and-verify across lanes under the same "
                                    "joint-acceptance window and needs --mtp-joint-acceptance");
    }
    if (options.flash_next.ngram_prefetch && !mtp_rounds) {
        throw std::invalid_argument("--ngram-prefetch reads the anchor column's n-gram rows while the MTP "
                                    "drafter runs and needs --spec mtp (or Qwen4's --spec dflash2 --draft-model)");
    }
    if (options.flash_next.cpu_verify_misses && !mtp_rounds) {
        throw std::invalid_argument("--cpu-verify-misses computes MTP verification rounds' misses on the CPU and "
                                    "needs --spec mtp (or Qwen4's --spec dflash2 --draft-model)");
    }
    if (options.flash_next.gdn_async_commit && !mtp_rounds) {
        throw std::invalid_argument("--gdn-async-commit folds MTP verification commits on a side stream and needs "
                                    "--spec mtp (or Qwen4's --spec dflash2 --draft-model)");
    }
    if (options.flash_next.prefill_cpu_max_columns != 8 && options.flash_next.prefill_cpu_share.num == 0) {
        throw std::invalid_argument("--prefill-cpu-max-columns widens the CPU share of prefill calls and needs "
                                    "--prefill-cpu-share");
    }
    if (options.flash_next.prefill_cpu_all_columns != 0 && options.flash_next.prefill_cpu_share.num == 0) {
        throw std::invalid_argument("--prefill-cpu-all-columns widens the CPU share of short prefill calls and needs "
                                    "--prefill-cpu-share");
    }
    if (cpu_verify_workers_set && !options.flash_next.cpu_verify_misses &&
        options.flash_next.prefill_cpu_share.num == 0) {
        throw std::invalid_argument("--cpu-verify-workers sizes the CPU team of --cpu-verify-misses and "
                                    "--prefill-cpu-share: add one of them");
    }
    if (options.context_store_path.empty() &&
        (context_store_tuning || options.context_store_max_gib)) {
        throw std::invalid_argument("--context-store-* options require --context-store");
    }
    if (!options.context_store_path.empty() && !options.allow_prefix_reuse) {
        throw std::invalid_argument("--no-prefix-reuse cannot be combined with --context-store");
    }
    for (const auto& peer : options.context_store_peers) {
        if (peer.lexically_normal() == options.context_store_path.lexically_normal()) {
            throw std::invalid_argument(
                "--context-store-peer must be another engine's store, not --context-store itself");
        }
    }
    if (options.context_store_s3_endpoint.empty() != options.context_store_s3_bucket.empty()) {
        throw std::invalid_argument(
            "--context-store-s3-endpoint and --context-store-s3-bucket go together");
    }
    if (options.context_store_s3_endpoint.empty() &&
        (!options.context_store_s3_prefix.empty() ||
         options.context_store_s3_region != "us-east-1" ||
         options.context_store_s3_upload_delay_seconds != 30)) {
        throw std::invalid_argument("--context-store-s3-prefix, --context-store-s3-region and "
                                    "--context-store-s3-upload-delay-seconds require "
                                    "--context-store-s3-endpoint");
    }
    if (!options.context_store_s3_endpoint.empty()) {
        const std::string& endpoint = options.context_store_s3_endpoint;
        if (endpoint.rfind("http://", 0) != 0 && endpoint.rfind("https://", 0) != 0) {
            throw std::invalid_argument(
                "--context-store-s3-endpoint must start with http:// or https://");
        }
        for (const unsigned char c : options.context_store_s3_prefix) {
            const bool plain = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                               (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-' ||
                               c == '/';
            if (!plain) {
                throw std::invalid_argument(
                    "--context-store-s3-prefix may contain only letters, digits and . _ - /");
            }
        }
        if (!options.context_store_s3_prefix.empty() &&
            options.context_store_s3_prefix.back() != '/') {
            options.context_store_s3_prefix.push_back('/');
        }
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.fit_context_floor != 0) {
        if (options.fit_context_floor > options.max_context) {
            throw std::invalid_argument("--fit-context must not exceed --max-context");
        }
        if (options.kv_capacity.mode != KvCapacityMode::Explicit ||
            options.kv_capacity.explicit_tokens != options.max_context) {
            throw std::invalid_argument("--fit-context sizes the KV pool with the context; leave "
                                        "--kv-capacity unset or equal to --max-context");
        }
    }
    // The Engine and each model's startup refine this: above 8 lanes only Inkling-2 and Qwen3.5-family
    // models whose rounds above 8 lanes draft nothing (--spec none, or --mtp-batch-drafts).
    static_assert(kMaximumInkling2Concurrency == kMaximumConcurrency);
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,16]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    if (options.progress_anchor_tokens % options.prefill_chunk != 0) {
        throw std::invalid_argument("--progress-anchor-tokens must be 0 or a multiple of --prefill-chunk");
    }
    if (options.progress_anchors_shared && options.progress_anchor_tokens == 0) {
        throw std::invalid_argument("--progress-anchors-shared needs --progress-anchor-tokens");
    }
    if (options.progress_anchor_tokens != 0 && !options.allow_prefix_reuse) {
        throw std::invalid_argument("--progress-anchor-tokens cannot be combined with --no-prefix-reuse");
    }
    if (options.prefill_schedule.stall_budget_ms > kMaximumPrefillStallBudgetMs) {
        throw std::invalid_argument("--prefill-stall-budget-ms must be at most 60000");
    }
    if (options.prefill_schedule.yield_remaining_ms > kMaximumPrefillYieldRemainingMs) {
        throw std::invalid_argument("--yield-long-prefill-ms must be at most 3600000");
    }
    if (options.prefill_schedule.decode_share_percent > kMaximumPrefillDecodeSharePercent) {
        throw std::invalid_argument("--prefill-decode-share must be at most 90");
    }
    if (options.prefill_schedule.layer_slices > kMaximumPrefillLayerSlices) {
        throw std::invalid_argument("--prefill-layer-slices must be at most 16");
    }
    if (options.prefill_schedule.batch_tokens > kMaximumPrefillBatchTokens) {
        throw std::invalid_argument("--prefill-batch-tokens must be at most 65536");
    }
    if (options.prefill_schedule.batch_tokens != 0 &&
        (options.prefill_schedule.stall_budget_ms != 0 ||
         options.prefill_schedule.decode_share_percent != 0)) {
        throw std::invalid_argument("--prefill-batch-tokens cannot be combined with "
                                    "--prefill-stall-budget-ms or --prefill-decode-share");
    }
    models::qwen3_5::validate_lossy_prefill_options(options.lossy_prefill);
    if (options.speed_fast) {
        // --speed fast (Inkling-2, lossy; docs/maintainer/inkling2-model.md, "Speed fast"): what the command line did
        // not set explicitly takes the preset's value.
        auto& spec = options.speculative;
        if (spec.backend == SpeculativeBackend::None && !given.backend) { spec.backend = SpeculativeBackend::DSpark; }
        if (!is_block_drafter(spec)) {
            throw std::invalid_argument("--speed fast is for Inkling-2 and drafts with its block drafter (--spec dspark, or --spec dflash2 --draft-model)");
        }
        if (options.max_concurrency > 1) {
            // Batched Inkling-2 decode runs without the drafter, which is what --speed fast changes.
            throw std::invalid_argument("--speed fast drafts with one request at a time: use --max-concurrency 1");
        }
        if (!given.draft_tokens) {
            spec.draft_tokens  = product::kSpeedFastDraftTokens;
            given.draft_tokens = true;
        }
        spec.dspark_greedy_keep  = product::kSpeedFastGreedyKeep;
        spec.dspark_lookup_match = product::kSpeedFastLookupMatch;
        if (options.dense_q8 == DenseQ8::Off) { options.dense_q8 = DenseQ8::Head; }
    }
    product::apply_speculative_defaults(options.speculative);
    product::apply_speculative_cli_defaults(options.speculative, given);
    product::validate_speculative_cli_options(options.speculative, given);
    if (options.flash_next.moe_gate_up_registers && !options.flash_next.moe_precast_input) {
        throw std::invalid_argument("--moe-gate-up-registers reads the input that --moe-precast-input casts once "
                                    "per call: add --moe-precast-input");
    }
    if (options.flash_next.no_hc_int8 && (options.flash_next.hc_int8 || options.flash_next.hc_fused_read)) {
        throw std::invalid_argument("--no-hc-int8 keeps the BF16 mixers: remove --hc-int8 and --hc-fused-read, or "
                                    "--no-hc-int8");
    }
    if (options.flash_next.hc_fused_read && !options.flash_next.hc_int8) {
        throw std::invalid_argument("--hc-fused-read reads the int8 mixer copies that --hc-int8 makes: add --hc-int8");
    }
    if (options.vision_residency == VisionResidency::Overlay && !options.enable_vision) {
        throw std::invalid_argument("--vision-residency overlay requires --vision");
    }
    if (options.max_output_tokens && *options.max_output_tokens <= 0) {
        throw std::invalid_argument("--max-output-tokens must be positive");
    }
    if (options.default_max_tokens && *options.default_max_tokens <= 0) {
        throw std::invalid_argument("--default-max-tokens must be positive");
    }
    if (!artifact_given && !options.router()) {
        throw std::invalid_argument(
            "artifact path is required (or --models-dir / --models-preset for router mode)");
    }
    if (artifact_given && options.router()) {
        throw std::invalid_argument(
            "router mode takes its models from --models-dir / --models-preset, not an artifact "
            "path");
    }
    if (!router_only_flag.empty() && !options.router()) {
        throw std::invalid_argument(router_only_flag +
                                    " applies to router mode (--models-dir / --models-preset)");
    }
    if (options.sleep_idle_seconds != 0 && !options.suspend.enabled && !options.router()) {
        throw std::invalid_argument("--sleep-idle-seconds requires --model-suspend");
    }
    return options;
}

enum class FlagKind : std::uint8_t { Unknown, Switch, Value };

// What the flag loop makes of `flag` alone: the parser is the one list of flags, so a key a
// config file sets to false (which adds no word) is checked against it.
FlagKind flag_kind(const std::string& flag) {
    std::vector<std::string> words{"ninfer-serve", "probe.ninfer", flag};
    std::vector<char*> argv;
    for (std::string& word : words) { argv.push_back(word.data()); }
    std::size_t current = std::string::npos;
    try {
        (void)parse_arguments(static_cast<int>(argv.size()), argv.data(),
                              std::vector<WordOrigin>(words.size()), current);
    } catch (const UnknownArgument&) {
        return FlagKind::Unknown;
    } catch (const MissingValue&) {
        return FlagKind::Value;
    } catch (const std::exception&) {
        // A switch the cross-checks want another option beside (--progress-anchors-shared).
    }
    return FlagKind::Switch;
}

// Whether words[i], a flag of this kind, takes the word after it.
bool takes_next(FlagKind kind, const std::vector<std::string>& words, std::size_t i) {
    if (i + 1 >= words.size()) { return false; }
    // The one flag whose value is optional: a number after it is its own.
    return kind == FlagKind::Value || (words[i] == "--relaxed-drafting" && looks_like_number(words[i + 1].c_str()));
}

struct GivenWords {
    GivenOptions options;
    ProfileMode mode = ProfileMode::Auto;
    std::string shapes_engine; // the first option given that does; empty: none
};

// What the words after the artifact path ask for. A word the parser refuses ends the walk: it says why.
GivenWords read_given(const std::vector<std::string>& words) {
    GivenWords out;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::string& flag = words[i];
        const FlagKind kind     = flag_kind(flag);
        if (kind == FlagKind::Unknown || flag.rfind("--", 0) != 0) { break; }
        if (kind == FlagKind::Value && i + 1 >= words.size()) { break; }
        const std::string option = flag.substr(2);
        const std::string value  = takes_next(kind, words, i) ? words[++i] : std::string();
        if (option == "profile") {
            out.mode = parse_profile_mode(value);
        } else if (option == "prefill-cublas" || option == "no-prefill-cublas") {
            // Both are options of their own, and the later one wins.
            out.options.values.erase("prefill-cublas");
            out.options.dropped.erase("prefill-cublas");
            if (option == "prefill-cublas") {
                out.options.values["prefill-cublas"] = value;
                if (out.shapes_engine.empty()) { out.shapes_engine = flag; }
            } else {
                out.options.dropped.insert("prefill-cublas");
            }
        } else if (option.rfind("no-", 0) == 0 && droppable_setting(std::string_view(option).substr(3))) {
            if (out.options.has(std::string_view(option).substr(3))) {
                throw std::invalid_argument(flag + " and --" + option.substr(3) + " cannot be combined");
            }
            out.options.dropped.insert(option.substr(3));
        } else if (option != "print-settings") {
            if (out.options.dropped.contains(option)) {
                throw std::invalid_argument("--no-" + option + " and " + flag + " cannot be combined");
            }
            out.options.values[option] = value;
            if (out.shapes_engine.empty() && !keeps_tuned_settings(option)) { out.shapes_engine = flag; }
        }
    }
    return out;
}

// A --config file's options with the command line's over them.
GivenWords combined(GivenWords file, const GivenWords& command_line) {
    for (const std::string& option : command_line.options.dropped) { file.options.values.erase(option); }
    file.options.dropped.insert(command_line.options.dropped.begin(), command_line.options.dropped.end());
    for (const auto& [option, value] : command_line.options.values) {
        file.options.dropped.erase(option);
        file.options.values[option] = value;
    }
    file.shapes_engine.clear();
    for (const auto& [option, value] : file.options.values) {
        if (!keeps_tuned_settings(option)) {
            file.shapes_engine = "--" + option;
            break;
        }
    }
    return file;
}

// The tuned settings `given` calls for on this artifact. `notice`: why there are none although the model has some.
std::vector<ProfileSetting> profile_settings(const std::filesystem::path& artifact, const GivenWords& given,
                                             std::string& notice) {
    if (given.mode == ProfileMode::None) { return {}; }
    std::optional<ArtifactFacts> facts;
    try {
        facts = describe_artifact(artifact);
    } catch (const std::exception&) {
        return {}; // loading the file says what is wrong with it
    }
    if (given.mode == ProfileMode::Auto && (!facts || !given.shapes_engine.empty())) {
        if (facts) {
            notice = "the settings measured for this model are off because " + given.shapes_engine +
                     " was given; add --profile tuned to use them beside your own options";
        }
        return {};
    }
    if (given.mode == ProfileMode::Auto && !measured_on(*facts, this_host())) {
        notice = "the settings for this model were not measured with this build of it on this card, so they are off; "
                 "--profile tuned uses them anyway";
        return {};
    }
    if (!facts) {
        throw std::invalid_argument("--profile tuned: " + artifact.filename().string() +
                                    " holds a model without measured settings; use --profile none");
    }
    return tuned_settings(*facts, this_host(), given.options);
}

// Takes every --prefer out of `words` (and the matching entries of a file's parallel lists).
std::vector<Preference> take_preferences(std::vector<std::string>& words, ConfigWords* file = nullptr) {
    std::vector<Preference> out;
    for (std::size_t i = 0; i < words.size();) {
        const bool value_of_another = i > 0 && takes_next(flag_kind(words[i - 1]), words, i - 1);
        if (words[i] != "--prefer" || value_of_another) {
            ++i;
            continue;
        }
        if (i + 1 >= words.size()) { throw std::invalid_argument("--prefer needs a value"); }
        out.push_back(parse_preference(words[i + 1]));
        out.back().from_file = file != nullptr;
        const auto cut = [&](auto& list) {
            const auto at = list.begin() + static_cast<std::ptrdiff_t>(i);
            list.erase(at, at + 2);
        };
        cut(words);
        if (file != nullptr) {
            cut(file->keys);
            cut(file->values);
        }
    }
    return out;
}

// The preferences the model can use and the user has not settled outright, added to `given`. `unused` says why others are
// left out. They leave the tuned settings on under --profile auto: a shared preference is no command line written out in full.
std::vector<Preference> usable_preferences(const std::filesystem::path& artifact, const std::vector<Preference>& preferences,
                                           GivenWords& given, std::vector<std::string>& unused) {
    std::map<std::string, Preference> wanted; // the last of each
    for (const Preference& preference : preferences) { wanted[preference.option] = preference; }
    const auto settled = [&](const std::string& option) { return given.options.has(option) || given.options.dropped.contains(option); };
    if (wanted.contains("spec") && settled("spec")) { wanted.erase("draft-tokens"); } // it was meant for the preferred method
    std::erase_if(wanted, [&](const auto& entry) { return settled(entry.first); });
    const auto leave_out = [&](const std::string& option, const std::string& why) {
        const auto it = wanted.find(option);
        if (it == wanted.end()) { return; }
        unused.push_back("left out " + option + (it->second.value.empty() ? "" : "=" + it->second.value) + ": " + why);
        wanted.erase(it);
    };
    if (const auto spec = wanted.find("spec"); spec != wanted.end()) {
        const std::string method = spec->second.value;
        bool drafter             = method == "dflash2" && given.options.has("draft-model");
        try {
            drafter = drafter || has_drafter(artifact, method);
        } catch (const std::exception&) {
            drafter = true; // loading the file says what is wrong with it
        }
        if (!drafter) {
            leave_out("spec", "this model file has no " + method + " drafter");
            leave_out("draft-tokens", "it was meant for " + method);
        }
    }
    if (wanted.contains("model-suspend") && !artifact_supports_suspend(artifact)) {
        leave_out("model-suspend", "this model cannot be suspended");
    }
    if (!wanted.contains("model-suspend") && !given.options.has("model-suspend")) {
        leave_out("sleep-idle-seconds", "it needs model-suspend, which is off");
    }
    std::vector<Preference> out;
    for (const auto& [option, preference] : wanted) {
        out.push_back(preference);
        given.options.values[option] = preference.value;
    }
    return out;
}

// The tuned settings beside the preferences. A drafting method and its draft count need each other: one preferred without
// the other, from the user or the tuned settings, is left out.
std::vector<ProfileSetting> settings_with_preferences(const std::filesystem::path& artifact, GivenWords& given,
                                                      std::vector<Preference>& preferred, std::string& notice,
                                                      std::vector<std::string>& unused) {
    std::vector<ProfileSetting> settings = profile_settings(artifact, given, notice);
    const auto in_force = [&](const char* option) {
        const auto tuned = std::ranges::find(settings, option, &ProfileSetting::option);
        return given.options.value_or(option, tuned == settings.end() ? "" : tuned->value);
    };
    const std::string spec = in_force("spec");
    std::string left_out;
    std::string why;
    if (spec.empty() || spec == "none") {
        left_out = "draft-tokens";
        why      = "no drafting method is on";
    } else if (in_force("draft-tokens").empty() && spec != "dspark" && !given.options.has("draft-model")) {
        left_out = "spec"; // DSpark and a --draft-model have a default count
        why      = "it needs a draft count too, as in --prefer draft-tokens=3";
    }
    const auto it = std::ranges::find(preferred, left_out, &Preference::option);
    if (it == preferred.end()) { return settings; }
    unused.push_back("left out " + left_out + "=" + it->value + ": " + why);
    preferred.erase(it);
    given.options.values.erase(left_out);
    notice.clear();
    return profile_settings(artifact, given, notice);
}

} // namespace

ServeOptions parse_serve_options(int argc, char** argv) {
    std::vector<std::string> raw;
    for (int i = 0; i < argc; ++i) { raw.emplace_back(argv[i] == nullptr ? "" : argv[i]); }
    // The tuned settings go first, after the artifact path, then the words of --config FILE, then the
    // command line's, so the later source wins wherever --config stands (the flag loop keeps the last
    // value). --help reads no file.
    std::vector<std::string> words;
    std::vector<WordOrigin> origins;
    const auto add = [&](std::string word, WordOrigin origin) {
        words.push_back(std::move(word));
        origins.push_back(std::move(origin));
    };
    const bool help        = raw.size() >= 2 && (raw[1] == "--help" || raw[1] == "-h");
    const std::size_t rest = raw.size() >= 2 && raw[1].rfind("--", 0) != 0 ? 2 : 1;
    std::optional<std::string> config;
    std::vector<std::string> command_line;
    for (std::size_t i = rest; i < raw.size(); ++i) {
        if (help || raw[i] != "--config") {
            command_line.push_back(raw[i]);
            continue;
        }
        if (config) { throw std::invalid_argument("--config may be given once"); }
        if (i + 1 >= raw.size()) { throw std::invalid_argument("--config needs a value"); }
        config = raw[++i];
    }
    ConfigWords file;
    if (config) {
        file = read_serve_config(*config);
        for (const std::string& key : file.false_keys) {
            const FlagKind kind = flag_kind("--" + key);
            if (kind == FlagKind::Unknown) {
                throw std::invalid_argument(*config + ": unknown key \"" + key + "\"");
            }
            if (kind == FlagKind::Value) {
                throw std::invalid_argument(*config + ": \"" + key +
                                            "\" takes a value, not false");
            }
        }
    }

    for (std::size_t i = 0; i < std::min(rest, raw.size()); ++i) { add(raw[i], {}); }
    std::string notice;
    std::string tuned;
    std::vector<Preference> preferred;
    std::vector<std::string> unused;
    GivenWords given;
    if (!help) {
        // A router passes them on: each model answers for itself.
        std::vector<Preference> asked;
        if (rest == 2) {
            asked                                = take_preferences(file.words, &file);
            const std::vector<Preference> typed = take_preferences(command_line);
            asked.insert(asked.end(), typed.begin(), typed.end());
        }
        given = read_given(command_line);
        if (config) {
            GivenWords from_file = read_given(file.words);
            for (const std::string& key : file.false_keys) {
                if (droppable_setting(key)) { from_file.options.dropped.insert(key); }
            }
            const bool named = std::find(command_line.begin(), command_line.end(), "--profile") != command_line.end();
            const ProfileMode mode = named ? given.mode : from_file.mode;
            given                  = combined(std::move(from_file), given);
            given.mode             = mode;
        }
        if (rest == 2) {
            preferred = usable_preferences(raw[1], asked, given, unused);
            for (const ProfileSetting& setting : settings_with_preferences(raw[1], given, preferred, notice, unused)) {
                add("--" + setting.option, {.file = kTunedOrigin, .key = setting.option});
                tuned += (tuned.empty() ? "--" : " --") + setting.option;
                if (!setting.value.empty()) { tuned += " " + setting.value; }
                if (!setting.value.empty()) {
                    add(setting.value, {.file = kTunedOrigin, .key = setting.option, .value = true});
                }
            }
        }
    }
    for (std::size_t i = 0; i < file.words.size(); ++i) {
        if (given.options.dropped.contains(file.keys[i])) { continue; }
        add(file.words[i], {.file = *config, .key = file.keys[i], .value = file.values[i]});
    }
    for (const Preference& preference : preferred) {
        WordOrigin origin;
        if (preference.from_file) { origin = {.file = *config, .key = "prefer"}; }
        add("--" + preference.option, origin);
        origin.value = preference.from_file;
        if (!preference.value.empty()) { add(preference.value, origin); }
    }
    for (const std::string& word : command_line) { add(word, {}); }

    std::vector<char*> pointers;
    for (std::string& word : words) { pointers.push_back(word.data()); }
    std::size_t current = std::string::npos;
    ServeOptions options;
    try {
        options = parse_arguments(static_cast<int>(pointers.size()), pointers.data(), origins,
                                  current);
    } catch (const ConfigError&) {
        throw;
    } catch (const std::invalid_argument& error) {
        // A value the file gave that its option refuses: name the file and the key.
        if (current < origins.size() && !origins[current].file.empty()) {
            throw std::invalid_argument(origins[current].file + ": \"" + origins[current].key +
                                        "\": " + error.what());
        }
        throw;
    }
    // Secret-bearing values are redacted: these are provenance only.
    options.profile_notice = std::move(notice);
    options.tuned_settings = std::move(tuned);
    options.unused_preferences = std::move(unused);
    if (!options.admin_key.empty() && options.admin_key == options.api_key) {
        throw std::invalid_argument("--admin-key must differ from --api-key: every client holds "
                                    "the API key");
    }
    options.startup_argv   = redacted(raw);
    options.effective_argv = redacted(words);
    if (config) {
        options.setting_sources["--config"] = "cli";
        for (const std::string& key : file.false_keys) {
            // Unless the command line set it.
            options.setting_sources.emplace("--" + key, "default");
        }
    }
    return options;
}

std::string settings_json(const ServeOptions& options) {
    // Nothing is left for the tuned settings to fill in when this is read back.
    nlohmann::ordered_json out{{"profile", "none"}};
    const std::vector<std::string>& words = options.effective_argv;
    for (std::size_t i = 1; i < words.size(); ++i) {
        const std::string& flag = words[i];
        if (flag.rfind("--", 0) != 0) { continue; } // the artifact
        const std::string option     = flag.substr(2);
        nlohmann::ordered_json value = true;
        if (takes_next(flag_kind(flag), words, i)) {
            value = words[++i];
            // Numbers as numbers, where that writes the same word.
            const auto number = nlohmann::ordered_json::parse(words[i], nullptr, false);
            if (number.is_number() && number.dump() == words[i]) { value = number; }
        }
        const bool drops_setting = option.rfind("no-", 0) == 0 &&
                                   droppable_setting(std::string_view(option).substr(3)) &&
                                   option != "no-prefill-cublas"; // an option of its own
        if (option == "api-key" || option == "admin-key" || option == "profile" || option == "print-settings" || drops_setting) { continue; }
        if (repeatable_serve_option(option)) {
            out[option].push_back(value);
            continue;
        }
        out.erase(option); // the last value, at its place: --no-prefill-cublas after --prefill-cublas
        out[option] = value;
    }
    return out.dump(2) + "\n";
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_name.empty()) {
        throw std::logic_error("loaded artifact model name must not be empty");
    }
    return std::string(artifact_model_name);
}

} // namespace ninfer::serve
