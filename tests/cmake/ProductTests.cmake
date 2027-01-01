ninfer_add_test(ninfer_media_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_decode.cpp"
  LIBRARIES ninfer_media_decode)

ninfer_add_test(ninfer_prompt_input_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_input.cpp"
  LIBRARIES ninfer_product_prompt_input)

ninfer_add_test(ninfer_pretty_logging_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pretty_logging.cpp"
  LIBRARIES ninfer_product_logging)

# ninfer-perplexity's evaluation code (host C++), for its own test and the Flash-Next forward
# harness's KLD gate. One library, because the bundled tests would otherwise each define it.
add_library(ninfer_perplexity_evaluation STATIC ${PROJECT_SOURCE_DIR}/apps/perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer_perplexity_evaluation)
target_include_directories(ninfer_perplexity_evaluation PUBLIC ${PROJECT_SOURCE_DIR}/apps/perplexity)
target_link_libraries(ninfer_perplexity_evaluation PUBLIC ninfer_core)

ninfer_add_test(ninfer_perplexity_evaluation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_perplexity_evaluation.cpp"
  LIBRARIES ninfer_perplexity_evaluation ninfer_core)

ninfer_add_test(ninfer_kv_format_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_format.cpp")

ninfer_add_test(ninfer_cli_options_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_options.cpp" ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES ninfer_runtime_support ninfer_product_logging)

target_include_directories(ninfer_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)

ninfer_add_test(ninfer_cli_dispatch_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_dispatch.cpp")
target_include_directories(ninfer_cli_dispatch_test PRIVATE ${PROJECT_SOURCE_DIR}/apps)

ninfer_add_test(ninfer_openai_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_schema.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_responses_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_responses_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses_store.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_anthropic_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_anthropic_schema.cpp"
  LIBRARIES ninfer_serve)

# NEEDS_SOURCE_DIR: shipped_profiles_parse reads the launchers' profiles under scripts/profiles/.
ninfer_add_test(ninfer_serve_options_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_options.cpp"
  LIBRARIES ninfer_serve ninfer_serve_config_file ninfer_artifact)

ninfer_add_test(ninfer_model_registry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_model_registry.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging)

ninfer_add_test(ninfer_router_server_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_router_server.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging)

ninfer_add_test(ninfer_request_log_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_request_log.cpp"
  LIBRARIES ninfer_serve ninfer_product_version)

ninfer_add_test(ninfer_load_report_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_load_report.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_slots_report_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_slots_report.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_metrics_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_metrics.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_gpu_telemetry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gpu_telemetry.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_http_error_handler_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_error_handler.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging)

ninfer_add_test(ninfer_http_residency_routes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_residency_routes.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging)

ninfer_add_test(ninfer_http_security_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_security.cpp"
  LIBRARIES ninfer_serve_security)

ninfer_add_test(ninfer_idempotent_replies_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_idempotent_replies.cpp"
  LIBRARIES ninfer_serve_replies)

ninfer_add_test(ninfer_open_browser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_open_browser.cpp"
  LIBRARIES ninfer_serve_open_browser)

ninfer_add_test(ninfer_serve_config_file_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_config_file.cpp"
  LIBRARIES ninfer_serve_config_file)

ninfer_add_test(ninfer_serving_profile_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serving_profile.cpp"
  LIBRARIES ninfer_serve_profile ninfer_artifact)

ninfer_add_test(ninfer_history_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_history_store.cpp"
  LIBRARIES ninfer_serve_history ninfer_sqlite ninfer::json)

ninfer_add_test(ninfer_history_routes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_history_routes.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging)

ninfer_add_test(ninfer_dashboard_page_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_dashboard_page.cpp"
  LIBRARIES ninfer_serve_dashboard)

ninfer_add_test(ninfer_http_transport_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_transport.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_s3_object_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_s3_object_store.cpp"
  LIBRARIES ninfer_s3_object_store)
set_tests_properties(ninfer_s3_object_store_test PROPERTIES SKIP_RETURN_CODE 77)
