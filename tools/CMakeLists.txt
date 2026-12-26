# Standalone CUDA enumeration probe, plus a real DeviceContext construction check.
#
# It deliberately does not link ninfer_core. The enumeration half needs to answer "which CUDA
# indices are the two cards, and can they reach each other" before the model loader is involved,
# on a machine where the answer is not obvious -- a display GPU commonly takes cuda=0 even when
# nvidia-smi lists it elsewhere, so the indices for --devices must be read from a CUDA-level
# enumeration rather than assumed.
#
# device.cu is compiled in directly rather than linked from the core, with cuda_build_target.cpp, the
# only other core source it needs. That costs two translation units and keeps the probe around 1 MB
# instead of the ~500 MB a core link would produce -- which matters because this binary gets
# uploaded to rented hardware to be run there.
add_executable(ninfer-multi-gpu-probe
  multi_gpu_probe.cu
  ${CMAKE_SOURCE_DIR}/src/core/cuda_build_target.cpp
  ${CMAKE_SOURCE_DIR}/src/core/device.cu)
# The definitions src/core/CMakeLists.txt sets do not reach this directory. PTX is always 1 here:
# the probe sets CUDA_ARCHITECTURES without "-real", whatever NINFER_CUDA_PTX says.
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/core/device.cu PROPERTIES COMPILE_DEFINITIONS
  "NINFER_BUILD_COMPUTE_CAPABILITY=${CMAKE_CUDA_ARCHITECTURES};NINFER_BUILD_PTX=1")
target_include_directories(ninfer-multi-gpu-probe PRIVATE ${CMAKE_SOURCE_DIR}/src)
set_target_properties(ninfer-multi-gpu-probe PROPERTIES
  CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")

# Go/no-go probe for tensor-parallel all-reduce transports (peer push, mapped host, staged host,
# optionally NCCL): per-collective latency in graphs, a correctness soak, and the pinned-memory
# portability check. Standalone like the probe above, so it can be uploaded to rented hardware.
add_executable(ninfer-tp-probe tp_probe.cu)
set_target_properties(ninfer-tp-probe PROPERTIES
  CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")

# Measures what the dequantise-to-int8 prefill route would cost on the weight side: the group-scale
# spread within a row, and the relative L2 of reconstructing a weight as int8 with one scale per
# row. Reads the real artifact, because the answer depends on the actual scale distribution.
add_executable(ninfer-w4-row-scale-error w4_row_scale_error.cpp)
target_link_libraries(ninfer-w4-row-scale-error PRIVATE ninfer_artifact)
ninfer_internal_includes(ninfer-w4-row-scale-error)
set_target_properties(ninfer-w4-row-scale-error PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")

# Rewrites a Flash-Next server's saved expert state as the default state shipped beside the model
# (identity: the artifact id), for a release. Compiles expert_state.cpp directly, as it needs no
# CUDA, instead of linking the model runtime.
add_executable(ninfer-qwen4-exp-expert-state-export
  qwen4_exp_expert_state_export.cpp
  ${CMAKE_SOURCE_DIR}/src/models/qwen4_exp/program/expert_cache/expert_state.cpp)
target_link_libraries(ninfer-qwen4-exp-expert-state-export PRIVATE ninfer_artifact)
ninfer_internal_includes(ninfer-qwen4-exp-expert-state-export)
set_target_properties(ninfer-qwen4-exp-expert-state-export PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")
