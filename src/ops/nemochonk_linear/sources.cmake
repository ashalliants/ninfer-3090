# Written for NInfer-3090 (NemoChonk's dense weights in fewer bytes).
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nemochonk_linear.cu"
)
