# Nanbeige (Nanbeige4.3-3B): config, parameter binding (all parameters device resident), and the
# text Program that runs one sequence through its `num_layer_visits` layer visits (22 layers x 2
# loops), dense attention (RoPE GQA, no q/k/v norm, no gate) and a dense SiLU (SwiGLU) MLP.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/program/dflash2_drafter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/text_program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/q8_weights.cu"
  "${CMAKE_CURRENT_LIST_DIR}/execution/verify_argmax.cu"
)
