// Written for NInfer-3090. See instance_report.h.

#include "runtime/engine/instance_report.h"

#include <cuda_runtime.h>

namespace ninfer::runtime {

std::uint64_t device_free_bytes() noexcept {
    std::size_t free_bytes = 0, total_bytes = 0;
    return cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess ? static_cast<std::uint64_t>(free_bytes) : std::uint64_t{0};
}

KvCapacityResolution explicit_kv_resolution(std::uint32_t max_context, std::uint32_t page_groups, std::uint64_t reservation_bytes,
                                            std::uint64_t after_weights) {
    KvCapacityResolution out;
    out.mode                          = KvCapacityMode::Explicit;
    out.requested_context             = max_context;
    out.main_page_groups              = page_groups;
    out.maximum_main_page_groups      = page_groups;
    out.resolved_tokens               = max_context;
    out.runtime_reservation_bytes     = reservation_bytes;
    out.available_after_weights_bytes = after_weights;
    out.available_after_startup_bytes = device_free_bytes();
    out.planned_slack_bytes           = after_weights > reservation_bytes ? after_weights - reservation_bytes : 0;
    return out;
}

LoadSummary base_load_summary(models::Architecture architecture, const std::string& model_name, const artifact::ArtifactId& artifact_id,
                              const artifact::MaterializationStats& stats, std::chrono::steady_clock::time_point start) {
    LoadSummary out;
    out.architecture         = std::string(models::architecture_name(architecture));
    out.model_name           = model_name;
    out.artifact_id          = artifact::artifact_id_hex(artifact_id);
    out.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.upload_seconds       = stats.upload_seconds;
    out.artifact_bytes_read  = stats.read_bytes;
    out.host_to_device_bytes = stats.h2d_bytes;
    out.peak_staging_bytes   = stats.peak_staging_bytes;
    out.pinned_weight_bytes  = stats.pinned_bytes;
    out.device_object_count  = stats.device_object_count;
    out.host_object_count    = stats.host_object_count;
    return out;
}

} // namespace ninfer::runtime
