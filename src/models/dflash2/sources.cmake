# DFlash2 drafters (SGLang's DFlash2DraftModel) for any target that lends its embedding and head: the release reader
# and the device program. Inkling-2-Mini and Qwen4-35B-A3B use them.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/release.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/program.cpp"
)
