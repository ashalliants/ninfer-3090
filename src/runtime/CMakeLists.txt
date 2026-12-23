add_library(ninfer_runtime_support STATIC
  engine/compaction/summary_registry.cpp
  engine/compaction/summary_split.cpp
  engine/compaction/summary_strategy.cpp
  engine/compaction/vcc_projector.cpp
  engine/context_cache/context_cost.cpp
  engine/context_cache/context_cost_defaults.cpp
  engine/context_store/context_store.cpp
  engine/host_cache.cpp
  engine/kv_capacity.cpp
  engine/public_types.cpp
)
ninfer_internal_includes(ninfer_runtime_support)
target_link_libraries(ninfer_runtime_support PUBLIC ninfer_core PRIVATE ninfer::json ${NINFER_ZSTD_TARGET})

# Public Engine and common contracts; model execution remains in the model layer.
add_library(ninfer_engine STATIC
  engine/model_instance.cpp
  engine/model_program.cpp
  engine/instance_report.cpp
  engine/dsv4_instance.cpp
  engine/nemochonk_instance.cpp
  engine/nanbeige_instance.cpp
  engine/qwen4_exp_instance.cpp
  engine/inkling2_core.cpp
  contract/sampling.cpp
  engine/engine.cpp
)
ninfer_internal_includes(ninfer_engine)
target_include_directories(ninfer_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ninfer_engine PRIVATE
  ninfer_model_runtime
  ninfer_artifact
  ninfer_core
  ninfer_runtime_support
  ninfer_ops
  ninfer_text
  ninfer_grammar
  ninfer_media_decode)
if(MSVC)
  # engine.cpp instantiates the Engine for every model: more sections than a plain COFF object holds.
  set_source_files_properties(engine/engine.cpp PROPERTIES COMPILE_OPTIONS /bigobj)
endif()
add_library(ninfer::engine ALIAS ninfer_engine)
if(MSVC)
  # One template instantiation per model core: at the default object format's limit of 65,279 sections (C1128).
  set_source_files_properties(engine/engine.cpp PROPERTIES COMPILE_OPTIONS /bigobj)
endif()
