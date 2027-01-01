# The Host/Origin checks and key comparison: string logic alone, so its test builds host-only.
add_library(ninfer_serve_security STATIC http_security.cpp)
ninfer_internal_includes(ninfer_serve_security)

# --open-chat: finding and starting a browser, no other dependencies, so its test builds host-only.
add_library(ninfer_serve_open_browser STATIC open_browser.cpp)
ninfer_internal_includes(ninfer_serve_open_browser)
target_link_libraries(ninfer_serve_open_browser PRIVATE Threads::Threads $<$<BOOL:${WIN32}>:shell32>)

# --config FILE: the JSON reader alone, so its test builds host-only.
add_library(ninfer_serve_config_file STATIC serve_config_file.cpp)
ninfer_internal_includes(ninfer_serve_config_file)
target_link_libraries(ninfer_serve_config_file PRIVATE ninfer::json)

# --profile: the settings measured for each model. Reads only the artifact's directory, so its test builds host-only.
add_library(ninfer_serve_profile STATIC serving_profile.cpp)
ninfer_internal_includes(ninfer_serve_profile)
target_link_libraries(ninfer_serve_profile PRIVATE ninfer_artifact)

# --history: the SQLite file alone, so its test builds host-only.
add_library(ninfer_serve_history STATIC history_store.cpp)
ninfer_internal_includes(ninfer_serve_history)
target_link_libraries(ninfer_serve_history PRIVATE ninfer_sqlite ninfer::json Threads::Threads)

# Idempotency-Key: recording and replaying replies, over the HTTP library alone, so its test builds
# host-only.
add_library(ninfer_serve_replies STATIC idempotent_replies.cpp)
ninfer_internal_includes(ninfer_serve_replies)
target_link_libraries(ninfer_serve_replies PUBLIC ninfer::httplib Threads::Threads)

# The browser pages, embedded in the binary; no dependencies, so its test builds host-only.
include(${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake)
add_library(ninfer_serve_dashboard STATIC dashboard_page.cpp)
ninfer_embed_file(ninfer_serve_dashboard dashboard/dashboard.html dashboard_html
  INCLUDES dashboard/ui.css dashboard/ui.js dashboard/stage.js)
ninfer_embed_file(ninfer_serve_dashboard dashboard/history.html history_html
  INCLUDES dashboard/ui.css dashboard/ui.js)
ninfer_embed_file(ninfer_serve_dashboard dashboard/chat.html chat_html
  INCLUDES dashboard/ui.css dashboard/ui.js dashboard/markdown.js)
ninfer_embed_file(ninfer_serve_dashboard dashboard/preview.html preview_html)
ninfer_internal_includes(ninfer_serve_dashboard)

add_library(ninfer_serve STATIC
  http_transport.cpp
  console_log.cpp
  request_validation.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  openai_common.cpp
  props.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  anthropic_reasoning_store.cpp
  openai_responses_store.cpp
  translate.cpp
  generation_service.cpp
  request_events.cpp
  operational_log.cpp
  request_log.cpp
  metrics.cpp
  http_server.cpp
  history_http.cpp
  history_recorder.cpp
  load_report.cpp
  slots_report.cpp
  openai_responses_http.cpp
  serve_options.cpp
  model_catalog.cpp
  model_registry.cpp
  unload_memory.cpp
  routed_model.cpp
  router_server.cpp
)
ninfer_internal_includes(ninfer_serve)
target_link_libraries(ninfer_serve
  PUBLIC ninfer_engine ninfer_serve_security ninfer_serve_open_browser ninfer_serve_history ninfer_serve_replies Threads::Threads ninfer::json ninfer::httplib
  PRIVATE ninfer_serve_dashboard ninfer_serve_config_file ninfer_serve_profile ninfer_media_acquire ninfer_s3_object_store ninfer_product_logging ninfer_product_version ninfer_grammar
          ${NINFER_CUDART_TARGET})
