target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/ffn.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/lora.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/gdn.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/mtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/numeric_tripwire.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/text.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/steering.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/value_centring.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/kv_codec_sim.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_overlay.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/draft.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/visual_scatter.cpp"
)

# Calibrated KV value means shipped per model (execution/value_centring.h).
include(${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake)
ninfer_embed_file(ninfer_model_runtime
                  ${CMAKE_CURRENT_LIST_DIR}/data/kv_value_means/qwen3.8-27b.kvmeans
                  qwen3_8_27b_kv_value_means)
ninfer_embed_file(ninfer_model_runtime
                  ${CMAKE_CURRENT_LIST_DIR}/data/kv_value_means/qwen3.6-35b-a3b.kvmeans
                  qwen3_6_35b_a3b_kv_value_means)
# Inkling-2-Mini's global visits (read by runtime/engine/inkling2_core.cpp, which centres its low-bit rings).
ninfer_embed_file(ninfer_model_runtime
                  ${CMAKE_CURRENT_LIST_DIR}/data/kv_value_means/inkling2-mini.kvmeans
                  inkling2_mini_kv_value_means)
