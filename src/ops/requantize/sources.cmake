# Requantizing GGML weights on the device (a draft head's IQ4_XS copy).
target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/requantize_iq4_xs.cu")
