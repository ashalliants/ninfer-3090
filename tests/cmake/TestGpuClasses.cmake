# Which tests need the GPU, and so the shared GPU lock (CLAUDE.md, "GPU lock").
#
# Every test is labelled gpu or cpu, and tools/run-tests.ps1 runs them differently:
#   cpu  runs in parallel with the GPU hidden (CUDA_VISIBLE_DEVICES=-1 on the test itself), with
#        no lock. It cannot touch the card, and one that wrongly needs it fails loudly.
#   gpu  runs one test at a time, each inside its own short hold of the lock.
#
# A test is gpu unless it is listed here, so a new test is safe by default: it takes the lock
# until someone shows it does not need it. To add one, run it with the GPU hidden
# (CUDA_VISIBLE_DEVICES=-1 ctest -R <name>); it belongs here only if it passes WITHOUT printing
# a skip. Exit code 0 is not enough: ninfer_multi_gpu_test prints "SKIP: no usable CUDA device"
# and still exits 0, and ninfer_vocabulary_transcode_test skips only its GPU half. Also check the
# test's sources for CUDA calls (cuda*, DeviceBuffer, PinnedHostBuffer, kernel launches).
#
# A cpu test that links no kernel also belongs on HostOnlyTests.cmake, which CI builds without nvcc.
set(NINFER_CPU_ONLY_TESTS
  ninfer_a4_g64_reference_test
  ninfer_anthropic_schema_test
  ninfer_artifact_mxfp4_test
  ninfer_artifact_reader_test
  ninfer_basalt_gpu_verify_test
  ninfer_bench_rows_check_test
  ninfer_bench_support_test
  ninfer_chat_templates_test
  ninfer_glimmer_chat_template_test
  ninfer_mistral5_chat_template_test
  ninfer_mistral5_output_test
  ninfer_nemochonk_frontend_test
  ninfer_glimmer_output_test
  ninfer_glimmer_constraints_test
  ninfer_glimmer_tokenizer_test
  ninfer_qwen3_5_minicpm5_tokenizer_test
  ninfer_nemochonk_tokenizer_test
  ninfer_card_profile_test
  ninfer_chunked_reservation_test
  ninfer_stream_a8_registration_test
  ninfer_cli_dispatch_test
  ninfer_kv_format_test
  ninfer_cli_options_test
  ninfer_context_cost_measure_test
  ninfer_context_cost_test
  ninfer_context_store_binding_test
  ninfer_context_store_test
  ninfer_store_writer_room_test
  ninfer_cooperative_kernels_env_test
  ninfer_cuda_build_target_test
  ninfer_cuda_device_cache_test
  ninfer_dashboard_page_test
  ninfer_device_sync_invalid_test
  ninfer_display_outputs_test
  ninfer_effective_thinking_budget_test
  ninfer_engine_scheduling_test
  ninfer_history_routes_test
  ninfer_history_store_test
  ninfer_host_sampling_test
  ninfer_dsv4_engine_plan_test
  ninfer_nemochonk_plan_test
  ninfer_nemochonk_program_test
  ninfer_nemochonk_expert_placement_test
  ninfer_nemochonk_load_test
  ninfer_nanbeige_engine_plan_test
  ninfer_config_limits_test
  ninfer_model_program_test
  ninfer_inkling2_prefill_plan_test
  ninfer_inkling2_prefix_pool_test
  ninfer_inkling2_queue_test
  ninfer_inkling2_request_test
  ninfer_inkling2_reasoning_loop_test
  ninfer_dsv4_frontend_real_test
  ninfer_dsv4_perf_model_test
  ninfer_qwen3_5_dsv4_tokenizer_test
  ninfer_qwen3_5_inkling2_tokenizer_test
  ninfer_qwen3_5_nanbeige_tokenizer_test
  ninfer_dsv4_expert_tiers_test
  ninfer_dsv4_prefix_reuse_test
  ninfer_dsv4_expert_trace_replay_test
  ninfer_expert_lfru_test
  ninfer_flash_next_perf_model_test
  ninfer_gdn_head_map_test
  ninfer_gdn_replay_records_test
  ninfer_ggml_blocks_decode_test
  ninfer_ggml_linear_affine_test
  ninfer_ggml_linear_registry_test
  ninfer_ggml_mma_emulation_test
  ninfer_grammar_test
  ninfer_inkling2_constraint_test
  ninfer_greedy_identity_test
  ninfer_hadamard_overlap_test
  ninfer_hc_int8_codec_test
  ninfer_host_arena_replay_test
  ninfer_host_cache_test
  ninfer_host_timing_test
  ninfer_host_worker_pool_test
  ninfer_http_error_handler_test
  ninfer_http_residency_routes_test
  ninfer_http_security_test
  ninfer_http_transport_test
  ninfer_idempotent_replies_test
  ninfer_inkling2_lora_loader_test
  ninfer_inkling2_reference_test
  ninfer_nemochonk_moe_reference_test
  ninfer_nemochonk_dsa_reference_test
  ninfer_nemochonk_gdp_reference_test
  ninfer_interleaved_ab_test
  ninfer_jinja_test
  ninfer_json_schema_oracle_test
  ninfer_json_schema_test
  ninfer_qwen_xml_arguments_test
  ninfer_grammar_rule_cache_test
  ninfer_kernel_bandwidth_test
  ninfer_kv_capacity_test
  ninfer_gpu_telemetry_test
  ninfer_kv_plane_types_test
  ninfer_load_report_test
  ninfer_media_decode_test
  ninfer_metrics_test
  ninfer_moe_cpu_selection_test
  ninfer_moe_dispatch_plan_test
  ninfer_numeric_tripwire_host_test
  ninfer_offloaded_moe_cpu_test
  ninfer_open_browser_test
  ninfer_openai_responses_store_test
  ninfer_openai_responses_test
  ninfer_openai_schema_test
  ninfer_perf_model_test
  ninfer_perplexity_evaluation_test
  ninfer_prefill_stall_probe_test
  ninfer_prefill_pacing_test
  ninfer_prefill_yield_test
  ninfer_lossy_prefill_sweep_test
  ninfer_prefill_depth_sweep_test
  ninfer_prefill_time_model_test
  ninfer_pretty_logging_test
  ninfer_prompt_input_test
  ninfer_public_api_test
  ninfer_qwen3_5_frontend_test
  ninfer_qwen3_5_context_rows_test
  ninfer_qwen3_5_prefill_state_cuts_test
  ninfer_qwen3_5_graft_loader_test
  ninfer_qwen3_5_lora_loader_test
  ninfer_qwen3_5_control_vector_test
  ninfer_qwen3_5_value_centring_test
  ninfer_qwen3_5_kv_transform_test
  ninfer_qwen3_5_draft_window_policy_test
  ninfer_qwen3_5_loading_test
  ninfer_qwen3_5_lossy_exact_end_test
  ninfer_qwen3_5_lossy_flow_test
  ninfer_qwen3_5_lossy_gap_map_test
  ninfer_qwen3_5_lossy_scout_plan_test
  ninfer_qwen3_5_lossy_selection_test
  ninfer_qwen3_5_mlp_a8_decode_test
  ninfer_qwen3_5_scout_a4_wiring_test
  ninfer_qwen3_5_mtp_graph_profiles_test
  ninfer_qwen3_5_ngram_proposer_test
  ninfer_qwen3_5_overlay_staging_test
  ninfer_qwen3_5_reasoning_loop_test
  ninfer_qwen3_5_runtime_mechanisms_test
  ninfer_qwen3_5_speculative_round_shapes_test
  ninfer_qwen3_5_state_image_layout_test
  ninfer_qwen3_5_text_positions_test
  ninfer_qwen3_5_tool_constraints_test
  ninfer_qwen3_5_tool_schema_oracle_test
  ninfer_qwen4_exp_context_cache_test
  ninfer_qwen4_exp_constrained_window_test
  ninfer_qwen4_exp_cpu_error_word_test
  ninfer_qwen4_exp_draft_policy_test
  ninfer_qwen4_exp_drafter_formats_test
  ninfer_qwen4_exp_dflash2_history_test
  ninfer_qwen4_exp_endpoint_room_test
  ninfer_qwen4_exp_lazy_kv_extent_test
  ninfer_qwen4_exp_logprobs_rows_test
  ninfer_qwen4_exp_resident_lane_test
  ninfer_qwen4_exp_expert_cache_test
  ninfer_qwen4_exp_memory_plan_test
  ninfer_qwen4_exp_ngram_hash_test
  ninfer_qwen4_exp_steering_test
  ninfer_qwen4_exp_lora_test
  ninfer_qwen4_exp_ngram_volume_test
  ninfer_qwen4_exp_program_plan_test
  ninfer_qwen4_exp_ram_slots_test
  ninfer_qwen4_exp_rope_positions_test
  ninfer_read_only_file_test
  ninfer_recovery_loss_test
  ninfer_regex_choice_oracle_test
  ninfer_regex_choice_test
  ninfer_relaxed_accept_test
  ninfer_request_log_test
  ninfer_resource_manager_test
  ninfer_route_coverage_test
  ninfer_router_server_test
  ninfer_s3_object_store_test
  ninfer_sampling_defaults_test
  ninfer_scheduler_test
  ninfer_shared_prefix_scan_test
  ninfer_model_registry_test
  ninfer_serve_config_file_test
  ninfer_serve_soak_test
  ninfer_serve_options_test
  ninfer_serving_profile_test
  ninfer_side_stream_delay_test
  ninfer_slots_report_test
  ninfer_stderr_logging_check_test
  ninfer_stderr_logging_ratchet_test
  ninfer_tensor_test
  ninfer_tool_call_parser_test
  ninfer_vast_power_guard_test
  ninfer_vcc_projector_test
  ninfer_summary_strategy_test
  ninfer_wide_math_test
  ninfer_worker_recovery_test
)
# Drives scripts/vast/vast-up.sh, a bash script, so it is registered on POSIX hosts only (BenchSupportTests.cmake).
if(UNIX)
  list(APPEND NINFER_CPU_ONLY_TESTS ninfer_vast_up_test)
endif()

get_property(ninfer_all_tests DIRECTORY PROPERTY TESTS)
# Pure-Python, registered only where NumPy imports (BenchSupportTests.cmake), so never a stale name.
if("ninfer_dsv4_tools_test" IN_LIST ninfer_all_tests)
  list(APPEND NINFER_CPU_ONLY_TESTS ninfer_dsv4_tools_test)
endif()
# Registered only where NINFER_TORCH_PYTHON imports torch (models/nemochonk/tests.cmake); CPU only by construction.
if("ninfer_nemochonk_fixture" IN_LIST ninfer_all_tests)
  list(APPEND NINFER_CPU_ONLY_TESTS ninfer_nemochonk_fixture)
endif()
if("ninfer_nanbeige_fixture" IN_LIST ninfer_all_tests)
  list(APPEND NINFER_CPU_ONLY_TESTS ninfer_nanbeige_fixture)
endif()
foreach(test IN LISTS NINFER_CPU_ONLY_TESTS)
  # A stale name must not silently turn into "no test", leaving it on the GPU list unnoticed.
  if(NOT test IN_LIST ninfer_all_tests)
    message(FATAL_ERROR "NINFER_CPU_ONLY_TESTS names ${test}, which is not a registered test")
  endif()
endforeach()
foreach(test IN LISTS NINFER_HOST_ONLY_TESTS)
  if(NOT test IN_LIST NINFER_CPU_ONLY_TESTS)
    message(FATAL_ERROR "NINFER_HOST_ONLY_TESTS names ${test}, which is not on the cpu list")
  endif()
endforeach()

foreach(test IN LISTS ninfer_all_tests)
  # A host-only tree registers every test but builds only its own: only those are cpu there.
  if(test IN_LIST NINFER_CPU_ONLY_TESTS AND (NOT NINFER_HOST_ONLY OR test IN_LIST NINFER_HOST_ONLY_TESTS))
    set_property(TEST ${test} APPEND PROPERTY LABELS cpu)
    set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT CUDA_VISIBLE_DEVICES=-1)
  else()
    get_test_property(${test} LABELS labels)
    if(NOT labels MATCHES "(^|;)gpu(;|$)")
      set_property(TEST ${test} APPEND PROPERTY LABELS gpu)
    endif()
  endif()
endforeach()
