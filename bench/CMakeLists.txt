include(cmake/NinferBenchmarks.cmake)
include(ops/benchmarks.cmake)
include(inference/benchmarks.cmake)
include(context_cost/benchmarks.cmake)
include(models/qwen3_5/benchmarks.cmake)
include(models/nemochonk/benchmarks.cmake)

ninfer_finalize_bundle(ninfer_benches)

# A misspelt NINFER_STANDALONE_BENCHES entry would otherwise be ignored without a word.
foreach(name IN LISTS NINFER_STANDALONE_BENCHES)
  if(NOT TARGET ${name})
    message(FATAL_ERROR "NINFER_STANDALONE_BENCHES names ${name}, which is not a benchmark program")
  endif()
endforeach()
