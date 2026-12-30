# What the config parsers refuse because a file could otherwise size memory with a bare number. STANDALONE with the
# parsers' own sources, so it builds and runs without the kernels.
ninfer_add_test(ninfer_config_limits_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config_limits.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/dsv4/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nanbeige/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/inkling2/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen4_exp/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen4_exp/frontend/ngram_hash.cpp"
  LIBRARIES ninfer_artifact)
