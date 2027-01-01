#pragma once

#include "ninfer/types.h"
#include "product/logging/logging.h"
#include "serve/history_store.h"
#include "serve/request.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;
inline constexpr std::size_t kDefaultReplyReplayBytes     = 64ULL << 20;

// Hidden reasoning is plain text, small next to the Responses store's envelopes and contexts, so
// its byte budget is a fraction of the response store's rather than a second full copy of it.
constexpr std::size_t reasoning_store_max_bytes(std::size_t response_store_max_bytes) noexcept {
    return response_store_max_bytes / 16U;
}

struct ServeOptions {
    bool help_requested = false;
    std::string artifact_path;
    std::filesystem::path chat_template_path;
    std::string host = "127.0.0.1";
    int port         = 8080;
    std::string api_key;                          // empty => no auth
    // --admin-key: the only key the model lifecycle and context-store routes accept, when set
    // (refuse_credentials in http_server.h). Empty => they need what every other route needs.
    std::string admin_key;
    // --allowed-host NAME, repeatable: more names the Host check accepts (see make_host_policy).
    std::vector<std::string> allowed_hosts;
    std::optional<std::string> model_id_override; // unset => artifact metadata.name
    std::string request_log_jsonl;                // empty => structured request logging disabled
    // --request-log-lossy-detail: request_done records add lossy_prefill.kept_runs (the kept offsets
    // of the filtered part), which the lossy sweep's kept-block overlap reads. Off by default.
    bool request_log_lossy_detail = false;
    // --history FILE: where finished requests and token, speed and GPU totals are kept (numbers
    // only, history_store.h), and the most the file may take. Empty: none kept.
    std::string history_path;
    std::uint64_t history_max_bytes    = kDefaultHistoryMaxBytes;
    std::uint32_t max_context          = 8192;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(8192);
    // --fit-context MIN: --max-context becomes a ceiling the Engine lowers to what fits, never
    // below MIN (EngineOptions::fit_context_floor). 0 = off. After startup, max_context and
    // kv_capacity hold what the Engine resolved.
    std::uint32_t fit_context_floor    = 0;
    std::uint32_t max_concurrency      = 1;
    // Whether --max-concurrency was given; without it a model may serve its own default (NemoChonk: 4 lanes).
    bool max_concurrency_given         = false;
    // --spec was given, `none` included: the model's own default (NemoChonk's MTP drafts) does not apply.
    bool spec_given                    = false;
    std::uint32_t max_pending_requests = 16;
    // Admission waits behind the active set, so the deadline has to cover the generation
    // time of the requests ahead in the FIFO. One 1K-token response already runs past 15 s
    // at C1 on an RTX 3090, and a 6.5K-token one past 100 s; a 30 s deadline expired those
    // callers before they were ever admitted.
    std::uint32_t pending_timeout_ms   = 600000;
    std::uint32_t prefill_chunk        = 1024;
    bool prefill_chunk_explicit        = false; // --prefill-chunk given
    std::uint32_t progress_anchor_tokens = 0;
    bool progress_anchors_shared         = false;
    std::filesystem::path context_cost_presets;
    std::uint32_t log_stats_interval_ms    = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    // --reply-replay-mib: finished replies to requests with an Idempotency-Key, held in memory for
    // a client that lost its connection (IdempotentReplies). 0 ignores the header.
    std::size_t reply_replay_bytes         = kDefaultReplyReplayBytes;
    int device                             = 0;
    // Ordered CUDA devices, one pipeline stage each: primary first, also holding the embedding,
    // head and round state. Empty keeps the single-device route selected by `device`. Mutually
    // exclusive with --device.
    std::vector<int> devices;
    // Layers per stage, one count per entry of `devices`. Empty lets the engine choose.
    std::vector<std::uint32_t> stage_layers;
    KvCacheStorage kv_cache                = KvCacheStorage::BFloat16;
    // A per-layer KV cache (--kv-dtype rk4v4x8,int8x8): EngineOptions::kv_layers.
    std::vector<KvCacheStorage> kv_layers;
    // --kv-value-means auto|off|FILE: EngineOptions::kv_value_means.
    std::string kv_value_means = "auto";
    DenseQ8 dense_q8                       = DenseQ8::Off; // --dense-q8 head|all (Inkling-2)
    // --speed exact|fast (Inkling-2). fast is lossy: the 8-bit dense head, drafts a greedy round keeps at a tenth of the
    // top token's probability, up to 7 drafts a round and prompt lookup (apply_speed_preset).
    bool speed_fast = false;
    ExpertsMxfp8 experts_mxfp8             = ExpertsMxfp8::Auto; // --mxfp8-experts auto|on|off (Inkling-2)
    bool split_attention                   = true;         // --no-split-attention: false (Inkling-2)
    KvRings kv_rings                       = KvRings::Default; // --kv-dtype fp16|fp32 (Inkling-2)
    bool kv_cache_explicit                 = false; // the last --kv-dtype was a kv_cache form (bf16 included)
    PrefillMath prefill_math               = PrefillMath::Default; // --prefill-math tc|fp32 (Inkling-2)
    SpeculativeOptions speculative;
    // --relaxed-drafting [P]: EngineOptions::relaxed_drafting (nullopt: off; bare: 0.5).
    std::optional<float> relaxed_drafting;
    // --draft-context-rows N: EngineOptions::draft_context_rows (0: off).
    std::uint32_t draft_context_rows = 0;
    ContextCacheOptions context_cache;
    PrefillScheduleOptions prefill_schedule;
    LossyPrefillOptions lossy_prefill;
    bool enable_vision      = false;
    VisionResidency vision_residency       = VisionResidency::Resident;
    std::uint32_t vision_max_merged_tokens = 16384;
    bool use_cuda_graph     = true;
    // Qwen3.8-Flash-Next only: its n-gram volume, expert-cache state and memory headrooms.
    FlashNextOptions flash_next;
    bool lm_head_q4         = false;
    bool lm_head_q6         = false;
    bool embedding_q4       = false;
    bool embedding_q6       = false;
    bool mtp_experts_q4     = false;
    bool gdn_state_fp16     = false;
    bool numeric_tripwire   = false;
    float numeric_tripwire_limit = 65504.0f;
    bool admission_fit_check = false;
    bool admission_affinity  = false;
    bool mlp_a8_decode      = false;
    bool verify_a8          = kVerifyA8Default;
    bool prefill_a8         = true;
    bool prefill_cublas     = ninfer::kPrefillCublasDefault;
    bool prefill_cublas_projections = true;
    bool allow_prefix_reuse = true;
    // --model-suspend and its options: the residency API (suspend, resume) over fixed-address device
    // memory that a suspend gives back to the GPU. Needs CUDA virtual memory management.
    ModelSuspendOptions suspend;
    // --sleep-idle-seconds N: suspend the model after N seconds with no request (needs
    // --model-suspend). 0 leaves suspending to the HTTP API.
    std::uint32_t sleep_idle_seconds = 0;
    // Router mode (several models behind one server): no artifact argument; --models-dir and/or
    // --models-preset name the models, which load on demand. Every other option on the command line
    // applies to each model. Adapted from NInfer-all 0dcb1da9 (Apache-2.0).
    std::optional<std::filesystem::path> models_dir;
    std::optional<std::filesystem::path> models_preset;
    // Models loaded at once; zero means no limit.
    std::uint32_t models_max = 1;
    // A request for a model that is not loaded loads it.
    bool models_autoload = true;
    // --unload-idle-seconds N: unload a model that has been idle that long (router mode); zero keeps
    // it loaded.
    std::uint32_t unload_idle_seconds = 0;
    // The arguments after the artifact path, router options removed: what router mode starts each
    // model with.
    std::vector<std::string> model_arguments;

    [[nodiscard]] bool router() const noexcept { return models_dir || models_preset; }
    // --context-store DIR: keep retained sessions on disk so a restart or crash does not lose the
    // context cache. Empty disables it.
    std::filesystem::path context_store_path;
    // --context-store-max-gib N: unset lets the Engine take half the volume's free space.
    std::optional<std::uint64_t> context_store_max_gib;
    std::uint32_t context_store_ttl_hours      = 24 * 7;
    std::uint32_t context_store_idle_seconds   = 30;
    // --context-store-quiet-seconds N: background writes only after N s without a request (0: off).
    std::uint32_t context_store_quiet_seconds  = 0;
    // --context-store-buffer-mib N: the background writer's RAM budget (unset: the model chooses).
    std::optional<std::uint64_t> context_store_buffer_mib;
    // --context-store-memory-mib N: all RAM the store may hold while serving (unset: 16 GiB).
    std::optional<std::uint64_t> context_store_memory_mib;
    std::uint32_t context_store_restore_seconds = 120;
    std::uint32_t context_store_flush_seconds   = 60;
    // --context-store-compress: write new chunks zstd-compressed (disk and bucket).
    bool context_store_compress                 = false;
    // --context-store-peer DIR (repeatable): another engine's store directory on the same volume,
    // imported by hard link; --context-store-peer-poll-ms N: how often they are looked at.
    std::vector<std::filesystem::path> context_store_peers;
    std::uint32_t context_store_peer_poll_ms    = 250;
    // --context-store-s3-endpoint URL / --context-store-s3-bucket NAME: keep a copy of the store in
    // an S3-compatible bucket (credentials come from the environment, never the command line).
    std::string context_store_s3_endpoint;
    std::string context_store_s3_bucket;
    std::string context_store_s3_prefix; // "" or ending in '/'
    std::string context_store_s3_region = "us-east-1";
    // --context-store-s3-upload-delay-seconds N: how long a written session waits before upload.
    std::uint32_t context_store_s3_upload_delay_seconds = 30;
    // Exit non-zero shortly after the Engine latches unavailable after a worker failure, so a
    // supervisor restarts the process instead of leaving it holding VRAM and answering 503.
    bool exit_on_engine_failure = true;
    std::optional<bool> enable_thinking;
    std::optional<bool> preserve_thinking;
    // --tolerant-tool-calls: repair free (`tool_constraints:"auto"`) tool-call markup the strict
    // parser returns as text. Off keeps the strict all-or-nothing parse.
    bool tolerant_tool_calls = false;
    // --graft NAME=PATH, repeatable: grafts a request may select with "graft": NAME. A GGUF file is
    // a control vector, any other file a phantom-kv prompt graft (the model decides; see
    // docs/serving.md). Names are unique and contain no '+'.
    std::vector<GraftSource> grafts;
    // --default-graft NAME[+NAME]: the graft selection of a request that states none ("graft": ""
    // opts out). Empty means no default; otherwise every name is an entry of `grafts`.
    std::string default_graft;
    // --lora NAME=PATH, repeatable: PEFT LoRA adapters a request may select with "lora": NAME.
    std::vector<LoraSource> loras;
    // --default-lora NAME: adapter applied to a request that states none ("lora": "" opts out).
    // Empty means the base model; otherwise it names an entry of `loras`.
    std::string default_lora;
    std::optional<std::uint32_t> default_thinking_budget;
    // --reasoning-loop off|stop|conclude: the reasoning-loop guard for every thinking request,
    // constrained ones included (off by default).
    ninfer::ReasoningLoopAction reasoning_loop = ninfer::ReasoningLoopAction::Off;
    // Output limit for a request that omits one. Unset means the request's remaining context: see
    // request_limits().
    std::optional<int> default_max_tokens;
    // Upper bound on the output budget of every request, stated or derived; see docs/serving.md.
    std::optional<int> max_output_tokens;
    // Reasoning effort for a thinking-enabled request that states none. Never None: disabling
    // thinking by default is --no-thinking.
    std::optional<RequestedReasoningEffort> default_reasoning_effort;
    bool enable_cors       = false; // send permissive CORS headers for browser UIs
    bool open_chat         = false; // open the chat page in a browser once ready, for a person at the screen
    // Process-level explicit overrides layered between registered model/mode defaults and request
    // fields. An omitted seed is replaced per request with a fresh random seed.
    SamplingOverrides sampling_overrides;
    bool greedy                 = false; // --greedy: force temperature 0 (exact argmax)
    product::LogLevel log_level = product::LogLevel::Info;

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
    // The words the options were parsed from: a --config file's, then the command line's without
    // --config FILE. Redacted like startup_argv; provenance only.
    std::vector<std::string> effective_argv;
    // --print-settings: print settings_json and exit instead of serving.
    bool print_settings = false;
    // The tuned settings applied (--profile), as the options they are; empty for none.
    std::string tuned_settings;
    // Why --profile auto left the model's tuned settings off; empty when it did not.
    std::string profile_notice;
    // One line for each --prefer option the model cannot use, saying why.
    std::vector<std::string> unused_preferences;
    // Where each option given came from, by flag ("--max-context"): "cli", the --config path as
    // given, "tuned settings" (--profile), or "default" for a key the file set to false. An option missing here was not given.
    std::map<std::string, std::string> setting_sources;
};

// Parse-time limits. A request that omits max_tokens / max_completion_tokens / max_output_tokens
// gets --default-max-tokens when set; otherwise GenerationService gives it the remaining context
// once its prompt is prepared. The Engine reserves KV per execution unit and pauses a younger
// request when concurrent growth exhausts the pool, so a large derived budget no longer holds pages
// it never writes.
[[nodiscard]] inline RequestLimits request_limits(const ServeOptions& options) noexcept {
    return RequestLimits{.default_max_tokens = options.default_max_tokens,
                         .max_context        = static_cast<int>(options.max_context)};
}

// The output budget actually submitted: the request's own (stated or derived) budget, bounded by
// --max-output-tokens when set.
[[nodiscard]] inline std::uint32_t
bounded_output_budget(std::uint32_t requested, const std::optional<int>& max_output_tokens) noexcept {
    return max_output_tokens ? std::min(requested, static_cast<std::uint32_t>(*max_output_tokens))
                             : requested;
}

ServeOptions parse_serve_options(int argc, char** argv);
// The options in force as the JSON object --config reads: the last value of each, every value of a repeatable one.
// Without the API key, --profile and --print-settings.
[[nodiscard]] std::string settings_json(const ServeOptions& options);
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name);
std::string serve_usage_text(const char* argv0);

// The names of a graft selection: one name, or several joined by '+' ("persona+uncensored"). An
// empty selection has none; an empty name between separators is returned as such.
[[nodiscard]] std::vector<std::string> graft_selection_names(const std::string& selection);

// The defaults a loaded model's route can serve, checked at startup once the Engine reports its architecture.
// Inkling-2 applies one graft per request (its frontend refuses a '+' selection), so a '+'-joined
// --default-graft there would fail every request that omits "graft": refused instead. Other
// routes keep '+' combinations.
void validate_route_defaults(const ServeOptions& options, const std::string& architecture);

} // namespace ninfer::serve
