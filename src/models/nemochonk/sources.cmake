# NemoChonk-Nano-95B-A7B (Mistral 5 Nano), version one: config and parameter binding, and the forward pass over
# the NemoChonk kernels (docs/maintainer/nemochonk-model.md, "Runtime"). It reuses the shared Program (models/lane_program)
# and DeepSeek-V4's file-backed expert cache; resident expert mode keeps every record in VRAM frames or pinned RAM.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/expert_placement.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/resident_experts.cpp"
)
