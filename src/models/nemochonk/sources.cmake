# NemoChonk-Nano-95B-A7B (Mistral 5 Nano), version one: config and parameter binding, and the forward pass over
# the NemoChonk kernels (docs/maintainer/nemochonk-model.md, "Runtime"). It reuses DeepSeek-V4's single-lane Program
# and file-backed expert cache.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
)
