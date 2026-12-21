# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nemochonk_moe.cu"
)
