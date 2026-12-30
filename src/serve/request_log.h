#pragma once

// Optional full-precision JSONL measurement log. Human operational rendering is owned separately
// by operational_log.* and never consumes these serialized records.

#include "serve/request_events.h"
#include "serve/serve_options.h"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace spdlog {
class logger;
}

namespace ninfer::serve {

// 22 was the fork on top of upstream 21; upstream 23 is the preemption engine; 24 was the fork
// (structured output, thinking clamp, overlay, waiting/cancel counters) on top of upstream 23.
// Upstream 24 adds the request_scheduling event; 25 was the fork on top of upstream 24. Upstream
// 25 adds constraint observations and admission stats; 26 is the fork on top of upstream 25;
// 27 adds the reasoning-loop fields; 28 adds tool_call_parse.duplicate_parameters_repaired;
// 29 adds tool_call_parse.recovered_from_reasoning; 30 adds the Host allocator failure counters
// and free-run gauge to throughput records (context_cache.pressure.host_geometry_failures,
// host_shortage_failures, occupancy.host_context_free_extents); 32 adds
// preparation.degraded_media_items and preparation.dropped_media_items; 33 adds
// server.admin_key_configured to server_start.
inline constexpr int kRequestLogSchemaVersion        = 33;
inline constexpr const char* kRequestLogArtifactType = "ninfer_serve_request_log";

struct ServerLogEnvironment {
    int device = 0;
    std::string gpu_name;
    std::string gpu_uuid;
    std::uint64_t total_device_memory_bytes = 0;
    int compute_capability_major            = 0;
    int compute_capability_minor            = 0;
    std::string cuda_compile_version;
    std::string cuda_runtime_version;
    std::string cuda_driver_version;
};

// Pure JSON formatters are public to repository tests. Each return value is one complete JSON
// object without a trailing newline.
std::string format_server_start_json(
    const std::string& server_instance_id, std::uint64_t timestamp_unix_ms,
    const ServeOptions& options, const ninfer::EngineOptions& engine_options,
    const ninfer::ModelSamplingDefaults& sampling_defaults, const std::string& public_model_id,
    const ninfer::LoadSummary& load, const ninfer::MemorySummary& memory,
    const ServerLogEnvironment& environment, std::optional<std::uint64_t> artifact_size_bytes);
std::string format_request_start_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp_unix_ms,
                                      const RequestLogContext& context);
std::string
format_request_scheduling_json(const std::string& server_instance_id,
                               std::uint64_t timestamp_unix_ms, std::uint64_t request_id,
                               const std::string& http_request_id,
                               const ninfer::GenerationSchedulingObservation& observation);
std::string format_request_rejected_json(const std::string& server_instance_id,
                                         std::uint64_t timestamp_unix_ms,
                                         const RequestRejectionLogContext& context);
std::string format_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
// `lossy_detail` (--request-log-lossy-detail) adds lossy_prefill.kept_runs.
std::string format_request_done_json(const std::string& server_instance_id,
                                     std::uint64_t timestamp_unix_ms,
                                     const RequestLogContext& context,
                                     const GenerationOutcome& outcome, bool lossy_detail = false);
std::string format_request_error_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp_unix_ms,
                                      const RequestLogContext& context, const std::string& message);
std::string format_throughput_json(const std::string& server_instance_id,
                                   std::uint64_t timestamp_unix_ms, const ThroughputReport& report);

ServerLogEnvironment query_server_log_environment(int device);

// Opens in append mode so one campaign file can contain multiple independently started MTP/model
// blocks. Every line carries server_instance_id because request ids restart at one per process.
class JsonlRequestLog {
public:
    explicit JsonlRequestLog(const std::string& path,
                             const std::string& protected_artifact_path = {},
                             std::shared_ptr<spdlog::logger> logger     = {},
                             bool lossy_detail                          = false);

    JsonlRequestLog(const JsonlRequestLog&)            = delete;
    JsonlRequestLog& operator=(const JsonlRequestLog&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return output_.is_open(); }

    [[nodiscard]] const std::string& server_instance_id() const noexcept {
        return server_instance_id_;
    }

    void write_server_start(const ServeOptions& options,
                            const ninfer::EngineOptions& engine_options,
                            const ninfer::ModelSamplingDefaults& sampling_defaults,
                            const std::string& public_model_id, const ninfer::LoadSummary& load,
                            const ninfer::MemorySummary& memory);
    void write_request_start(const RequestLogContext& context);
    void write_request_scheduling(std::uint64_t request_id, const std::string& http_request_id,
                                  const ninfer::GenerationSchedulingObservation& observation);
    void write_request_rejected(const RequestRejectionLogContext& context);
    void write_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void write_request_error(const RequestLogContext& context, const std::string& message);
    void write_throughput(const ThroughputReport& report);

private:
    void append(std::string record);

    std::string path_;
    std::string server_instance_id_;
    std::ofstream output_;
    std::mutex mutex_;
    std::shared_ptr<spdlog::logger> logger_;
    bool failed_ = false;
    // --request-log-lossy-detail: request_done records carry lossy_prefill.kept_runs.
    bool lossy_detail_ = false;
};

} // namespace ninfer::serve
