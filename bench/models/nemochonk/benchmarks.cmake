# NemoChonk decode rounds below the Engine over a real artifact: B lanes, file-backed or resident experts, the
# rounds' time, the expert reads and (--profile) the forward's per-stage times.
ninfer_add_bench(ninfer_nemochonk_decode_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/decode_bench.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)
