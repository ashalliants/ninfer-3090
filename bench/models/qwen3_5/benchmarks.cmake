# Native target-private MTP proposal/verification microbenchmark. It enters through the target
# Program facade and executes the production round schedule over a real .ninfer artifact.
ninfer_add_bench(ninfer_qwen3_5_mtp_round_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/mtp_round_bench.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core)

# Complete production DFlash steady round: confirmed-context append, next proposal, target
# verification/acceptance, and host publication over a real 35B artifact.
ninfer_add_bench(ninfer_qwen3_5_dflash_round_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/dflash_round_bench.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core)

# CPU-only cost of preparing a long agentic chat turn (template, tokenization, media digests, the
# n-gram copy index) over a real artifact's frontend resources; no weight is read, no CUDA call.
ninfer_add_bench(ninfer_qwen3_5_frontend_prepare_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/frontend_prepare_bench.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core)
