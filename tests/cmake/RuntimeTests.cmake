ninfer_add_test(ninfer_scheduler_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_scheduler.cpp"
  LIBRARIES ninfer_runtime_support)

# Host half of the numeric tripwire: record codec, naive oracle, site names, log line, throttle.
ninfer_add_test(ninfer_numeric_tripwire_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_numeric_tripwire.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_prefill_pacing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefill_pacing.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_shared_prefix_scan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_shared_prefix_scan.cpp"
  LIBRARIES ninfer_runtime_support)

# DeepSeek-V4.1-Flash's Engine options, memory fit arithmetic and host token selection (header only).
ninfer_add_test(ninfer_dsv4_engine_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_dsv4_plan.cpp"
  LIBRARIES ninfer_runtime_support)

# Token selection on the host against the plain version it replaced (header only).
ninfer_add_test(ninfer_host_sampling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_host_sampling.cpp"
  LIBRARIES ninfer_runtime_support)

# Nanbeige's Engine options and the prefill chunk cap (header only). Dense: no expert cache.
ninfer_add_test(ninfer_nanbeige_engine_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_nanbeige_plan.cpp"
  LIBRARIES ninfer_runtime_support)

# Which implementation serves an artifact, and the shared option checks that depend on it.
ninfer_add_test(ninfer_model_program_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_model_program.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_artifact)

# Inkling-2's prefill partition: a resumed prompt runs a cold one's forward calls (header only).
ninfer_add_test(ninfer_inkling2_prefill_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_prefill_plan.cpp"
  LIBRARIES ninfer_runtime_support)

# Inkling-2's prefix-reuse pool: entries and shared pages under one budget (header only, #666).
ninfer_add_test(ninfer_inkling2_prefix_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_prefix_pool.cpp"
  LIBRARIES ninfer_runtime_support)

# The sweep of Inkling-2's expired and cancelled queued requests (header only).
ninfer_add_test(ninfer_inkling2_queue_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_queue.cpp"
  LIBRARIES ninfer_runtime_support)

# How an Inkling-2 request ends: its token commits, with a fake decoder.
# STANDALONE: it compiles reasoning_loop.cpp itself, which ninfer_inkling2_reasoning_loop_test puts in the bundle.
ninfer_add_test(ninfer_inkling2_request_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_request.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/reasoning_loop.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_prefill_yield_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefill_yield.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_engine_scheduling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_engine_scheduling.cpp"
  LIBRARIES ninfer_runtime_support ninfer_engine ninfer::json)

ninfer_add_test(ninfer_worker_recovery_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_worker_recovery.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_cost_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_cost.cpp"
  LIBRARIES ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_resource_manager_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_resource_manager.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_recovery_loss_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_recovery_loss.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_store_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_context_store.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_store_writer_room_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_store_writer_room.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_store_binding_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_store_binding.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_kv_capacity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_kv_capacity.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_vcc_projector_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_vcc_projector.cpp"
  LIBRARIES ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_summary_strategy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_summary_strategy.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_host_cache_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_cache.cpp"
  LIBRARIES ninfer_runtime_support ninfer_engine ninfer::json)

ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_sampling_defaults.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_effective_thinking_budget_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_effective_thinking_budget.cpp")
ninfer_add_test(ninfer_grammar_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_grammar.cpp"
  LIBRARIES ninfer_grammar)
# Inkling-2's constraint frame (models/inkling2/frontend/constraint.cpp) over the shared grammar; host only.
# STANDALONE: it compiles constraint.cpp itself, which the bundled ninfer_tests also links via the model runtime.
ninfer_add_test(ninfer_inkling2_constraint_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_constraint.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/inkling2/frontend/constraint.cpp"
  LIBRARIES ninfer_grammar)

# The Python oracles drive these probes by executable path, so they stay STANDALONE.
ninfer_add_test(ninfer_regex_choice_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_regex_choice.cpp"
  LIBRARIES ninfer_grammar ninfer::json)

add_test(NAME ninfer_regex_choice_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONUTF8=1" "NINFER_REGEX_PROBE=$<TARGET_FILE:ninfer_regex_choice_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_regex_choice.py)

ninfer_add_test(ninfer_json_schema_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_json_schema.cpp"
  LIBRARIES ninfer_grammar ninfer::json)

# Qwen XML tool arguments straight from the vendored converter: free-form strings share one rule
# (#538). Host only; reaches into xgrammar's private headers like ninfer_grammar does.
ninfer_add_test(ninfer_qwen_xml_arguments_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_qwen_xml_arguments.cpp"
  LIBRARIES ninfer_grammar ninfer_xgrammar ninfer::json)
target_include_directories(ninfer_qwen_xml_arguments_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(ninfer_qwen_xml_arguments_test SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

# The crossing-grammar token mask cache hashes mutually recursive rules, so repeated strict tools
# and the reasoning prefix reuse their masks (#538). Host only, like the test above.
ninfer_add_test(ninfer_grammar_rule_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_grammar_rule_cache.cpp"
  LIBRARIES ninfer_xgrammar ninfer::json)
target_include_directories(ninfer_grammar_rule_cache_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(ninfer_grammar_rule_cache_test SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

add_test(NAME ninfer_json_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONUTF8=1" "NINFER_SCHEMA_PROBE=$<TARGET_FILE:ninfer_json_schema_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_json_schema.py)
