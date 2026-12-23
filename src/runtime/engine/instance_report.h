#pragma once

// Written for NInfer-3090.
//
// What startup reports about a model instance on the minimal Program (DeepSeek-V4.1-Flash, NemoChonk, Nanbeige).

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "models/registry.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"

#include <chrono>
#include <cstdint>
#include <string>

namespace ninfer::runtime {

// Free memory of the current device (0: not known).
[[nodiscard]] std::uint64_t device_free_bytes() noexcept;

// The KV capacity of an instance whose context is --max-context: `page_groups` the Program accounts for, and
// `reservation_bytes` allocated beside the weights, which left `after_weights` bytes free. Reads the free memory now.
[[nodiscard]] KvCapacityResolution explicit_kv_resolution(std::uint32_t max_context, std::uint32_t page_groups,
                                                          std::uint64_t reservation_bytes, std::uint64_t after_weights);

// The load report from the materializer's counters; the caller adds the weight formats, notes and warnings, and
// whatever it loaded besides.
[[nodiscard]] LoadSummary base_load_summary(models::Architecture architecture, const std::string& model_name,
                                            const artifact::ArtifactId& artifact_id, const artifact::MaterializationStats& stats,
                                            std::chrono::steady_clock::time_point start);

} // namespace ninfer::runtime
